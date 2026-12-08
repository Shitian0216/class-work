"""Check native state/slot/replay boundaries and FK against MuJoCo on SEED."""
import json
import argparse
from pathlib import Path

import mujoco
import numpy as np
import torch

from .config import load_config, project_path
from .robot import SlotMap, load_robot, semantic_union
from .replay import Replay
from .seed import load_seed
from .sim import RobotEnv
from .task import RobotMDP

from .geometry import quat_to_mat


@torch.no_grad()
def check(config):
    torch.manual_seed(47)
    cfg = load_config(config)
    sim = dict(cfg["sim"], backend="mujoco", lie_down_reset_prob=0)
    specs = [load_robot(r, sim) for r in cfg["robots"]]
    slots = semantic_union(specs)
    result = {}
    for spec in specs:
        motion = load_seed(project_path(cfg["dataset"]["manifest"]), spec)
        mdp = RobotMDP(spec, motion, "cpu")
        slot = SlotMap(spec, slots, "cpu")
        probe = motion.clip_start + 20
        reference = motion.ref_state(probe)
        q = reference[4]
        torch.testing.assert_close(slot.unpack(slot.pack(q)), q)
        assert not torch.count_nonzero(slot.pack(q)[..., ~slot.mask.bool()])
        roots = motion._packed[probe, :7]
        data = mujoco.MjData(spec.model)
        pos, rot = [], []
        ids = [spec.model.body(name).id for name in spec.tracked]
        for root, joint in zip(roots, q, strict=True):
            data.qpos[:7] = root
            data.qpos[spec.q_addr] = joint
            mujoco.mj_kinematics(spec.model, data)
            pos.append(data.xpos[ids].copy())
            rot.append(data.xquat[ids].copy())
        actual_p, actual_R, *_ = motion.kin.forward(*reference)
        err = (actual_p - torch.tensor(np.stack(pos))).abs().max().item()
        torch.testing.assert_close(actual_p, torch.tensor(np.stack(pos)).float(), atol=2e-5, rtol=1e-5)
        torch.testing.assert_close(actual_R, quat_to_mat(torch.tensor(np.stack(rot)).float()), atol=2e-5, rtol=1e-5)
        replay = Replay(1000, 2, "cpu", spec.J)
        assert replay.storage_bytes == 2000*(4*(31+7*spec.J)+14)
        env = RobotEnv(spec, mdp, 2, sim, "cpu")
        on = torch.ones(2, dtype=torch.bool)
        f = motion.clip_end[:2] - 1
        env.reset(on, f, ~on, randomize=False)
        action = torch.zeros(2, spec.J)
        step = env.step(action)
        assert step["truncated"].all() and (env.ep_step == 0).all()
        assert not torch.equal(step["s1"], env.state()), "Reset leaked into the stored successor"
        replay.add(step)
        replay.add(env.step(action))
        window = replay.sample_window(24, 2)
        assert window["mask"][:,0].all() and not window["mask"][:,1].any()
        start, hist = replay.sample_start(64, 10)
        assert not start["a1_valid"].any()
        torch.testing.assert_close(hist["s"], start["s"].unsqueeze(1).expand_as(hist["s"]))
        assert mdp.obs(motion.ref_state(f), action, env.xi, f).shape[-1] == 12+3*spec.J
        assert motion.goal(f, 10).shape[-1] == 10*(15+2*spec.J)
        result[spec.id] = dict(native_joints=spec.J, valid_slots=int(slot.mask.sum()),
                               validated_lying_poses=len(motion.lie_frames), native_replay_bytes_per_transition=replay.storage_bytes//2000,
                               max_fk_position_delta_m=err, time_limit_boundary_passed=True)
    return dict(semantic_slots=slots, robots=result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="stage1/config.yaml")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = json.dumps(check(args.config), indent=2)
    if args.output:
        args.output.write_text(report + "\n")
    print(report)
