"""SEED evaluation: native ONNX closed loop and shared W open loop."""
import argparse
import json
import time
from pathlib import Path

import mujoco
import torch

from .geometry import matmul, so3_log, unflatten_state

from .config import project_path
from .inference import evaluation_split, load_models
from .seed import load_seed
from .sim import RobotEnv
from .task import RobotMDP


def observations(env, mdp, history, n_history, n_goal):
    state = unflatten_state(env.state())
    obs = mdp.obs(state, env.a_prev, env.xi, env.f).unsqueeze(1)
    if history is None:
        history = obs.expand(-1, n_history, -1).clone()
    else:
        history = torch.cat((history[:, 1:], obs), dim=1)
    goal = mdp.actor_goal(env.f, n_goal, state[1])
    return history, goal


def episode_env(spec, lib, mdp, frames, cfg, *, full_motion=False):
    device = frames.device
    backend = "mjwarp" if device.type == "cuda" else "mujoco"
    sim = dict(cfg["sim"], backend=backend, lie_down_reset_prob=0, zero_offset=0., com_offset=0.,
               wrist_payload=0., per_world_randomization=False)
    if sim.get("uni_domain_randomization", False):
        sim.update(friction=(1., 1.), floor_friction=1.0)
    if full_motion:
        sim["max_episode_steps"] = int((lib.clip_end[lib.clip_id[frames]] - frames).max())
    env = RobotEnv(spec, mdp, len(frames), sim, device)
    mask = torch.ones_like(frames, dtype=torch.bool)
    lie = torch.zeros_like(mask) if full_motion else (frames[:, None] == lib.lie_frames).any(-1)
    env.reset(mask, frames, lie, randomize=False)
    return env, lie


def angle(a, b):
    return so3_log(matmul(a.transpose(-1,-2), b)).norm(dim=-1)


def evaluate_closed_loop(spec, lib, mdp, cfg, actor, *, full_motion=False):
    frames = lib.clip_start.clone()
    if not full_motion:
        getup = lib.clip_id[lib.lie_frames]
        frames[getup] = lib.lie_frames
    env, lie = episode_env(spec, lib, mdp, frames, cfg, full_motion=full_motion)
    hist, h, g = None, cfg["training"]["history_frames"], cfg["training"]["goal_frames"]
    active = torch.ones_like(frames, dtype=torch.bool)
    complete, early = torch.zeros_like(active), torch.zeros_like(active)
    n_steps, upright_streak, success_at = [torch.zeros_like(frames) for _ in range(3)]
    errors = torch.zeros(len(frames), 4, device=frames.device)
    reward_sums = torch.zeros(len(frames), 3, device=frames.device)
    coef = cfg["sim"]["ctrl_dt"]
    target_end = lib.clip_end[lib.clip_id[frames]]
    target_steps = target_end - frames
    upto = int(target_steps.max()) if full_motion else cfg["evaluation"]["max_frames_per_clip"]
    upright_height = lib.root_p[target_end, 2] * 0.8
    hold = cfg["evaluation"]["recovery_hold_steps"]
    check_interval = 32 if frames.is_cuda else 1
    for i in range(1, upto+1):
        hist, goal = observations(env, mdp, hist, h, g)
        tr = env.step(actor(hist, goal).masked_fill(~active[:, None], 0), auto_reset=False, reward_terms=True)
        after = unflatten_state(tr["s1"])
        ref = lib.ref_state(env.f)
        metrics = torch.stack(((after[4]-ref[4]).abs().mean(-1), (after[0]-ref[0]).norm(dim=-1),
                               angle(ref[1], after[1]), tr["r"]), -1)
        errors += torch.where(active[:, None], metrics, 0.)
        terms = tr["reward_terms"]
        rewards = torch.stack((terms["track"], coef * mdp.cfg.w_action_rate * terms["action_rate"],
                               coef * mdp.cfg.w_joint_limit * terms["joint_limit"]), -1)
        reward_sums += torch.where(active[:, None], rewards, 0.)
        n_steps += active
        good = lie & active & ~tr["terminated"] & (after[0][:,2] >= upright_height) & (after[1][:,2,2] > 0.85)
        upright_streak = torch.where(good, upright_streak + 1, 0)
        success_at = torch.where((upright_streak >= hold) & (success_at == 0), i, success_at)
        complete |= active & (env.f == target_end) & ~tr["terminated"]
        early |= active & tr["terminated"]
        active &= ~(tr["terminated"] | tr["truncated"])
        if i % check_interval == 0 and not active.any():
            break
    # Uni-SuperMimic and MorphMimic normalize each return by the full reference length.
    returns = errors[:, 3].clone()
    max_returns = target_steps.float() * mdp.max_step_reward
    normalized = returns / max_returns
    executed = n_steps / target_steps
    track, action_change, joint_limit = (reward_sums / max_returns[:, None]).unbind(-1)
    breakdown = dict(early_stop_loss=1-executed, tracking_loss=executed-track,
                     action_change_loss=-action_change, soft_joint_limit_loss=-joint_limit)
    errors /= n_steps[:,None].clamp_min(1)
    errors, n_steps, target_steps, returns, normalized, complete, early, lie, success_at = (
        value.cpu() for value in (errors, n_steps, target_steps, returns, normalized, complete, early, lie, success_at)
    )
    breakdown = {key: value.cpu() for key, value in breakdown.items()}
    results = []
    dt = cfg["sim"]["ctrl_dt"]
    for i, key in enumerate(lib.keys):
        q, p, rot, reward = errors[i].tolist()
        results.append(dict(source_clip_id=key[0], source_variant=key[1], steps=int(n_steps[i]),
                            target_steps=int(target_steps[i]), return_sum=float(returns[i]),
                            normalized_return=float(normalized[i]),
                            completed=bool(complete[i]), physically_terminated=bool(early[i]),
                            capped=not bool(complete[i] | early[i]),
                            joint_mae_rad=q, root_position_error_m=p, root_rotation_error_rad=rot,
                            base_reward=reward, lying_start=bool(lie[i]),
                            return_breakdown={key: float(val[i]) for key, val in breakdown.items()},
                            recovery_time_s=float(success_at[i])*dt if success_at[i] else None))
    success = success_at > 0
    recovery = success_at[lie & success].float()*dt
    completion = int(complete.sum()) / len(frames)
    return dict(clips=len(frames), motion_completion_rate=completion, survival_pct=100 * completion,
                mean_return=float(normalized.mean()),
                return_breakdown={key: float(val.mean()) for key, val in breakdown.items()},
                physically_terminated=int(early.sum()), capped=int((~(early | complete)).sum()),
                joint_mae_rad=float(errors[:,0].mean()), root_position_error_m=float(errors[:,1].mean()),
                root_rotation_error_rad=float(errors[:,2].mean()), base_reward=float(errors[:,3].mean()),
                recovery_trials=int(lie.sum()), recovery_successes=int((lie & success).sum()),
                recovery_success_rate=float((lie & success).sum()/lie.sum()) if lie.any() else None,
                mean_recovery_time_s=float(recovery.mean()) if len(recovery) else None, details=results)


def evaluate_open_loop(index, spec, lib, mdp, cfg, sm, morph, world, actor):
    # Each horizon sees exactly the same initial state and prefix of actions.
    starts = []
    n = cfg["evaluation"]["open_loop_starts_per_clip"]
    for lo, hi in zip(lib.clip_start.tolist(), lib.clip_end.tolist(), strict=True):
        if hi - lo >= 32:
            starts.append(torch.linspace(lo, hi - 32, n).long().unique())
    if not starts:
        return {"trials": 0, "horizons": {}}
    frames = torch.cat(starts)
    env, _ = episode_env(spec, lib, mdp, frames, cfg)
    s = sm.state(unflatten_state(env.state()))
    ctx = sm.context(env.xi, cfg["sim"].get("wrist_payload", 0.0))
    n = len(frames)
    mb, mask = morph.expand(n, -1), sm.mask.expand(n, -1)
    mean, std, errstd = world.scales(torch.full((n,), index, dtype=torch.long))
    h, g = cfg["training"]["history_frames"], cfg["training"]["goal_frames"]
    horizons = {}
    hist = None
    ever_terminated = torch.zeros(n, dtype=torch.bool)
    for t in range(1, 33):
        hist, goal = observations(env, mdp, hist, h, g)
        step = env.step(actor(hist, goal), auto_reset=False)
        ever_terminated |= step["terminated"]
        s = world.step(s, sm.pack(step["a"]), ctx, mb, mask, mean, std, index)
        if t not in (8, 16, 32):
            continue
        native = sm.native_state(s)
        true = unflatten_state(step["s1"])
        normerr = (world.state_error(s, sm.state(true))/errstd).square()
        horizons[t] = dict(root_position_rmse_m=float((native[0]-true[0]).square().sum(-1).mean().sqrt()),
                           root_rotation_mae_rad=float(angle(true[1], native[1]).mean()),
                           joint_mae_rad=float((native[4]-true[4]).abs().mean()),
                           joint_velocity_mae_rad_s=float((native[5]-true[5]).abs().mean()),
                           root_normalized_mse=float(normerr[:, :12].mean()),
                           joint_normalized_mse=float(normerr[:, 12:][:, sm.mask.bool().repeat(2)].mean()),
                           physically_terminated_by_horizon=int(ever_terminated.sum()))
    return dict(trials=len(frames), action_source="native ONNX on actual MuJoCo observations",
                continue_physics_after_termination=True, horizons=horizons)


@torch.inference_mode()
def evaluate(checkpoint, onnx_dir, output):
    from .export import onnx_action, runtime

    state, specs, maps, morphs, _, world = load_models(checkpoint)
    cfg = state["config"]
    split = evaluation_split(cfg)
    report = dict(checkpoint_iteration=state["iteration"], simulator="MuJoCo CPU",
                  mujoco_version=mujoco.__version__, control_hz=50, split=split,
                  max_closed_loop_frames=cfg["evaluation"]["max_frames_per_clip"], robots={})
    if split == "validation" and not cfg["dataset"].get("packed_index"):
        report["held_out_split"] = "source_clip_id/validation"
    for i, (spec, sm, morph) in enumerate(zip(specs, maps, morphs, strict=True)):
        tick = time.perf_counter()
        lib = load_seed(project_path(cfg["dataset"]["manifest"]), spec, split=split,
                        cache_dtype=cfg["dataset"]["cache_dtype"])
        mdp = RobotMDP.from_training(spec, lib, "cpu", cfg["training"])
        session = runtime(Path(onnx_dir) / f"{spec.id}.onnx")
        actor = lambda o, g: torch.from_numpy(onnx_action(session, (o, g)))
        closed = evaluate_closed_loop(spec, lib, mdp, cfg, actor)
        op = evaluate_open_loop(i, spec, lib, mdp, cfg, sm, morph, world, actor)
        report["robots"][spec.id] = dict(closed_loop=closed, open_loop=op,
                                        validated_lying_poses=lib.reset_report,
                                        seconds=time.perf_counter()-tick)
        print(f"{spec.id}: {closed['clips']} {split} clips; completion {closed['motion_completion_rate']:.1%}; "
              f"recovery {closed['recovery_successes']}/{closed['recovery_trials']}; "
              f"{op['trials']} open-loop trials", flush=True)
    Path(output).write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--onnx", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    evaluate(args.checkpoint, args.onnx, args.output)


if __name__ == "__main__":
    main()
