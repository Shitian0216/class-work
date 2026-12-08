"""Evaluate recovery from prone, supine and side starts."""
import argparse
import json
from pathlib import Path

import torch
from .geometry import unflatten_state

from .config import project_path
from .eval_seed import (
    load_catalog, read_checkpoint, read_clip_list, read_packed_rollout, save_json,
)
from .evaluate import observations
from .getup import lying_start
from .hybrid_score import MotionTrackingScore, set_benchmark_foot_friction
from .inference import models_from_checkpoint
from .seed import SeedLibrary, SeedShards
from .sim import RobotEnv


@torch.inference_mode()
def evaluate(checkpoint, keys):
    state = read_checkpoint(checkpoint)
    cfg = state["config"]
    training = cfg["training"]
    device = torch.device("cpu")
    _, specs, slots, morphs, policy, _ = models_from_checkpoint(state, include_world=False, eval_device=device)
    ids = [spec.id for spec in specs]
    index = ids.index("roban")
    spec = specs[index]
    slot = slots[index]
    library = SeedShards(project_path(cfg["dataset"]["packed_index"]), ["roban"])
    catalogs, arrays, _ = load_catalog(library, [spec])
    chunk = [catalogs["roban"][key] for key in keys]
    motion = SeedLibrary(spec, [row[1] for row in chunk], device, "float32",
                         packed=read_packed_rollout(arrays, "roban", chunk))
    mdp = MotionTrackingScore.from_training(spec, motion, device, training)
    set_benchmark_foot_friction(spec)
    sim = dict(cfg["sim"], backend="mujoco", max_episode_steps=500, robustness=None,
               lie_down_reset_prob=0., friction=(1., 1.), floor_friction=1., zero_offset=0.,
               com_offset=0., wrist_payload=0., per_world_randomization=False)
    one_pose_starts = motion.clip_start.repeat_interleave(2)
    start = one_pose_starts.repeat(3)
    env = RobotEnv(spec, mdp, len(start), sim, device)
    env.q_lo, env.q_hi = mdp.soft_lo, mdp.soft_hi
    mask = torch.ones_like(start, dtype=torch.bool)
    env.reset(mask, start, torch.zeros_like(mask), randomize=False)
    initial = env.state()
    recovery = cfg.get("getup", {})
    heights = recovery.get("lie_height_m", (0.35, 0.55))
    torch.manual_seed(281)
    for i, distribution in enumerate(torch.eye(3).tolist()):
        pose = torch.arange(len(start)) // len(one_pose_starts) == i
        initial = lying_start(initial, pose, heights, distribution)
    env._commit(mask, initial, env.xi)
    history = None
    first_stand = torch.zeros_like(start)
    streak = torch.zeros_like(start)
    position_mask = slot.mask.expand(env.n, -1)
    for step in range(1, 501):
        history, goal = observations(env, mdp, history, training["history_frames"], training["goal_frames"])
        action = policy(slot.observation(history), slot.actor_goal(goal), morphs[index].expand(env.n, -1), position_mask, index)
        row = env.step(slot.unpack(action), auto_reset=False)
        position, orientation, *_ = unflatten_state(row["s1"])
        ref_pos, ref_rot, *_ = motion.ref_state(env.f)
        good = (position[:, 2] >= 0.8 * ref_pos[:, 2]) & (orientation[:, 2, 2] > 0.85) & (ref_rot[:, 2, 2] > 0.85)
        streak = torch.where(good, streak + 1, 0)
        first_stand = torch.where((first_stand == 0) & (streak >= 15), step, first_stand)
    poses = {}
    for name, steps, sustained in zip(("prone", "supine", "side"), first_stand.chunk(3), (streak >= 15).chunk(3), strict=True):
        seconds = (steps[steps > 0].double() * sim["ctrl_dt"]).tolist()
        poses[name] = dict(trials=len(steps), successes=len(seconds), upright_at_end=int(sustained.sum()),
                           mean_seconds=sum(seconds) / len(seconds) if seconds else None)
    return dict(iteration=state["iteration"], poses=poses)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    keys = sorted(key for key in read_clip_list(project_path("data/seed/benchmark_29.json"))[0] if "/walk_" in key[0])
    runs = []
    for checkpoint in args.checkpoints:
        runs.append(evaluate(checkpoint, keys))
        print(json.dumps(runs[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, dict(motions=keys, duration_s=10, hold_s=0.3, runs=runs), indent=2)


if __name__ == "__main__":
    main()
