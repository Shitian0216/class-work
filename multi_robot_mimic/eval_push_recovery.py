"""Test deterministic tracking through a push, allowing natural fall and recovery."""
import argparse
import json
from pathlib import Path

import torch

from .geometry import unflatten_state

from .config import project_path
from .eval_seed import load_catalog, read_checkpoint, read_clip_list, read_packed_rollout, save_json
from .evaluate import observations
from .hybrid_score import set_benchmark_foot_friction
from .inference import models_from_checkpoint
from .robot import SlotMap
from .seed import SeedLibrary, SeedShards
from .sim import RobotEnv
from .robust_tracking import StubbornScore


@torch.inference_mode()
def trials(spec, index, slots, morph, policy, cfg, motion, device, args):
    t = cfg["training"]
    mdp = StubbornScore.from_training(spec, motion, device, t, stubborn={
        "height_threshold_m": 0.25, "orientation_threshold_rad": torch.pi / 2, "termination_probability": 0.0,
    })
    set_benchmark_foot_friction(spec)
    start = motion.clip_start.repeat_interleave(4 * len(args.speeds))
    direction = torch.tensor(((1, 0), (0, 1), (-1, 0), (0, -1)), device=device)
    speeds = torch.tensor(args.speeds, device=device).repeat_interleave(4).repeat(len(motion.clip_start))
    sim = dict(cfg["sim"], backend="mjwarp" if device.type == "cuda" else "mujoco",
               max_episode_steps=args.push_step + args.recovery_steps, robustness=None,
               lie_down_reset_prob=0., friction=(1., 1.), floor_friction=1., zero_offset=0.,
               com_offset=0., wrist_payload=0., per_world_randomization=False)
    env = RobotEnv(spec, mdp, len(start), sim, device)
    env.q_lo, env.q_hi = mdp.soft_lo, mdp.soft_hi
    all_envs = torch.ones_like(start, dtype=torch.bool)
    env.reset(all_envs, start, torch.zeros_like(all_envs), randomize=False)
    arrived_upright, fell, recovered, recovered_in_motion = (torch.zeros_like(all_envs) for _ in range(4))
    reference_end = motion.clip_end[motion.clip_id[start]]
    low_streak, recovery_streak, fall_step, raised_step = (torch.zeros_like(start) for _ in range(4))
    history = None
    for step in range(sim["max_episode_steps"]):
        if step == args.push_step:
            current = unflatten_state(env.state())
            ref = motion.ref_state(env.f)
            arrived_upright = (current[1][:, 2, 2] > 0.85) & (ref[1][:, 2, 2] > 0.85) & (
                (current[0][:, 2] - ref[0][:, 2]).abs() <= 0.15)
            delta = speeds[:, None] * direction.repeat(len(start) // 4, 1) * arrived_upright[:, None]
            env.add_root_velocity_xy(delta, arrived_upright & (speeds > 0))
        history, goal = observations(env, mdp, history, t["history_frames"], t["goal_frames"])
        action = policy(slots.observation(history), slots.actor_goal(goal), morph.expand(env.n, -1),
                        slots.mask.expand(env.n, -1), index)
        row = env.step(slots.unpack(action), auto_reset=False, reward_terms=True)
        if step < args.push_step:
            continue
        current = unflatten_state(row["s1"])
        ref = motion.ref_state(env.f)
        height_delta = current[0][:, 2] - ref[0][:, 2]
        upright_reference = ref[1][:, 2, 2] > 0.85
        low = arrived_upright & upright_reference & (height_delta < -0.25) & (current[1][:, 2, 2] < 0.5)
        low_streak = torch.where(low, low_streak + 1, 0)
        new_fall = (low_streak >= 5) & ~fell
        fall_step = torch.where(new_fall, step - 4, fall_step)
        fell |= new_fall
        error = row["reward_terms"]["keypoint_error"]
        back = arrived_upright & upright_reference & (current[1][:, 2, 2] > 0.85)
        back &= (height_delta.abs() <= 0.15) & (error < 0.06)
        recovery_streak = torch.where(back, recovery_streak + 1, 0)
        new_recovery = fell & (recovery_streak >= 15) & ~recovered
        raised_step = torch.where(new_recovery, step, raised_step)
        recovered_in_motion |= new_recovery & (env.f < reference_end)
        recovered |= new_recovery
    records = []
    for speed in args.speeds:
        mask = speeds == speed
        tested, failed, stood = arrived_upright & mask, fell & mask, recovered & mask
        seconds = (raised_step[stood] - fall_step[stood]).float() * sim["ctrl_dt"]
        records.append(dict(speed_m_s=speed, trials=int(mask.sum()), upright_at_push=int(tested.sum()),
                            fell=int(failed.sum()), recovered_after_fall=int(stood.sum()),
                            recovered_before_reference_end=int((mask & recovered_in_motion).sum()),
                            tracking_at_end=int((mask & (recovery_streak >= 15)).sum()),
                            mean_recovery_seconds=float(seconds.mean()) if seconds.numel() else None))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--robot", action="append")
    parser.add_argument("--clip-list", type=Path, default=project_path("data/seed/benchmark_29.json"))
    parser.add_argument("--max-clips", type=int)
    parser.add_argument("--speeds", nargs="+", type=float, default=[0., 1.8, 3., 5.])
    parser.add_argument("--push-step", type=int, default=25)
    parser.add_argument("--recovery-steps", type=int, default=250)
    args = parser.parse_args()
    if (not 4 < args.push_step or not 15 <= args.recovery_steps or len(set(args.speeds)) != len(args.speeds)
            or not all(0 <= speed < float("inf") for speed in args.speeds)
            or (args.max_clips is not None and args.max_clips < 1)):
        parser.error("Use distinct nonnegative speeds and a test window long enough to measure recovery")
    device = torch.device(args.device)
    selected, _ = read_clip_list(args.clip_list)
    keys = sorted(key for key in selected if "/walk_" in key[0])[:args.max_clips]
    if not keys:
        parser.error("The list has no walking references")
    torch.set_float32_matmul_precision("highest")
    results = []
    for checkpoint in args.checkpoints:
        state = read_checkpoint(checkpoint)
        cfg = state["config"]
        _, specs, maps, morphs, policy, _ = models_from_checkpoint(state, include_world=False, eval_device=device)
        policy.to(device)
        ids = [spec.id for spec in specs]
        if set(args.robot or ids) - set(ids):
            parser.error(f"Robots in checkpoint: {', '.join(ids)}")
        record = dict(checkpoint=str(checkpoint.resolve()), iteration=state["iteration"], robot={})
        shards = SeedShards(project_path(cfg["dataset"]["packed_index"]), ids)
        catalogs, arrays, _ = load_catalog(shards, specs)
        for i, (spec, slot, morph) in enumerate(zip(specs, maps, morphs, strict=True)):
            if args.robot and spec.id not in args.robot:
                continue
            chunk = [catalogs[spec.id][key] for key in keys]
            if any(end - start <= args.push_step for _, _, start, end in chunk):
                parser.error("The push occurs after the end of a selected reference")
            motion = SeedLibrary(spec, [item[1] for item in chunk], device, "float32",
                                 packed=read_packed_rollout(arrays, spec.id, chunk))
            slots = SlotMap(spec, slot.names, device, sensor_only=slot.sensor_only)
            record["robot"][spec.id] = trials(spec, i, slots, morph.to(device), policy, cfg, motion, device, args)
            print(json.dumps({"iteration": state["iteration"], spec.id: record["robot"][spec.id]}), flush=True)
        results.append(record)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    save_json(args.output, dict(push_step=args.push_step, recovery_steps=args.recovery_steps, motions=keys,
                                runs=results), indent=2)


if __name__ == "__main__":
    main()
