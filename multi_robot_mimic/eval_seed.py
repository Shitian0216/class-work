"""Deterministic full-clip EMA evaluation under the selected tracking protocol."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from math import fsum, isfinite
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch.multiprocessing import spawn
from torch.utils.tensorboard import SummaryWriter

from .morph_constants import ANCHOR_IDX, DT, NUM_BODIES, NUM_JOINTS, R_MAX, STATE_DIM
from .morph_reward import hard_termination, tracking_reward
from .morph_state import StateParts, join_state
from .geometry import mat_to_quat, matvec, unflatten_state

from .config import project_path
from .evaluate import observations
from .hybrid_score import TRACKING_ERRORS, MotionTrackingScore, set_benchmark_foot_friction
from .inference import models_from_checkpoint
from .robot import SlotMap
from .seed import SeedLibrary, SeedShards
from .sim import RobotEnv
from .robust_tracking import heading_inverse
from .task import RobotMDP


def save_json(path, payload, indent=None):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(payload, indent=indent, allow_nan=False) + "\n")
    partial.replace(path)


def motion_key(entry):
    return entry["source_clip_id"], entry.get("source_variant", "original")


PUSH_STEP = 25
RECOVERY_STEPS = 250
PUSH_DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def push_plan(entry):
    digest = hashlib.sha256(json.dumps(motion_key(entry)).encode()).digest()
    return min(PUSH_STEP, entry["length_50hz"] - 2), PUSH_DIRECTIONS[digest[0] % 4]


class PushRecovery:
    def __init__(self, push_steps, target_steps):
        self.push_steps = push_steps
        self.target_steps = target_steps
        self.upright_at_push = torch.zeros_like(push_steps, dtype=torch.bool)
        self.low_streak = torch.zeros_like(push_steps)
        self.tracking_streak = torch.zeros_like(push_steps)
        self.fall_step = torch.full_like(push_steps, -1)
        self.recovery_step = torch.full_like(push_steps, -1)

    def record_push(self, env, mdp, pushed):
        p, r = unflatten_state(env.state())[:2]
        rp, rr = mdp.motion.ref_state(env.f)[:2]
        self.upright_at_push |= pushed & (r[:, 2, 2] > 0.85) & (rr[:, 2, 2] > 0.85) & (
            (p[:, 2] - rp[:, 2]).abs() <= 0.15)

    def observing(self, step):
        return self.upright_at_push & (step >= self.push_steps) & (step < self.push_steps + RECOVERY_STEPS) & (
            self.recovery_step < 0)

    def update(self, mdp, states, frames, step, observing):
        state = unflatten_state(states)
        p, r = state[:2]
        rp, rr = mdp.motion.ref_state(frames)[:2]
        height = p[:, 2] - rp[:, 2]
        eligible = observing & (rr[:, 2, 2] > 0.85)
        low = eligible & (height < -0.25) & (r[:, 2, 2] < 0.5)
        self.low_streak = torch.where(low, self.low_streak + 1, 0)
        self.fall_step.masked_fill_((self.low_streak >= 5) & (self.fall_step < 0), step - 4)
        back = eligible & (self.fall_step >= 0) & (height.abs() <= 0.15) & (r[:, 2, 2] > 0.85)
        ids = back.nonzero().flatten()
        if ids.numel():
            picked = tuple(x[ids] for x in state)
            links = mdp.tracked_bodies(mdp.kin.forward(*picked))[0]
            ref_links = mdp.tracked_bodies(mdp.motion.body_state(frames[ids]))[0]
            local = matvec(heading_inverse(r[ids]).unsqueeze(-3), links - p[ids, None])
            ref_local = matvec(heading_inverse(rr[ids]).unsqueeze(-3), ref_links - rp[ids, None])
            back[ids] = (local - ref_local).norm(dim=-1).mean(dim=-1) < 0.06
        self.tracking_streak = torch.where(back, self.tracking_streak + 1, 0)
        self.recovery_step.masked_fill_(back & (self.tracking_streak >= 15), step)

    def rows(self):
        result = []
        for upright, fall, recovery, target in zip(self.upright_at_push.tolist(), self.fall_step.tolist(),
                                                  self.recovery_step.tolist(), self.target_steps.tolist(),
                                                  strict=True):
            result.append(dict(upright_at_push=upright, fell=fall >= 0, recovered_after_fall=recovery >= 0,
                               recovered_before_reference_end=0 <= recovery < target - 1,
                               recovery_seconds=(recovery - fall) * DT if recovery >= 0 else None))
        return result


def read_clip_list(path):
    raw = path.read_bytes()
    rows = json.loads(raw)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty JSON array of motion IDs")
    keys = []
    for row in rows:
        if isinstance(row, str):
            key = (row, "original")
        elif isinstance(row, dict):
            key = (row.get("source_clip_id"), row.get("source_variant", "original"))
        else:
            raise ValueError("Each row must be a source clip ID or an object with source_clip_id")
        if any(not isinstance(part, str) or not part for part in key):
            raise ValueError("Clip IDs and variants must be nonempty strings")
        keys.append(key)
    selection = frozenset(keys)
    if len(selection) != len(keys):
        raise ValueError("The clip list contains duplicate motion identities")
    return selection, hashlib.sha256(raw).hexdigest()


def _clip_list_cache_path(shards, robot_id, selection):
    index_sha = hashlib.sha256(shards.path.read_bytes()).hexdigest()[:16]
    list_sha = hashlib.sha256(json.dumps(sorted(selection), separators=(",", ":")).encode()).hexdigest()[:16]
    return shards.path.parent / "clip_list_cache" / f"{index_sha}_{list_sha}_{robot_id}.json"


def _load_selected_catalog(shards, spec, selection, load_arrays):
    cache_path = _clip_list_cache_path(shards, spec.id, selection)
    catalog, arrays = {}, {}
    rows = None
    if cache_path.is_file():
        try:
            payload = json.loads(cache_path.read_bytes())
            if isinstance(payload, list):
                rows = payload
        except (OSError, ValueError):
            rows = None
    if rows is None:
        rows = []
        for shard, name in enumerate(shards.names):
            entries, values = shards.read(shard, spec)
            offset = 0
            for entry in entries:
                end = offset + entry["length_50hz"]
                key = motion_key(entry)
                if key in selection:
                    if key in catalog or end - offset < 2:
                        raise ValueError(f"{spec.id}/{name}: duplicate or empty motion {key}")
                    catalog[key] = (shard, entry, offset, end)
                    rows.append([shard, entry, offset, end])
                    if load_arrays and (spec.id, shard) not in arrays:
                        arrays[spec.id, shard] = values
                offset = end
        if len(catalog) == len(selection):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not cache_path.is_file():
                    save_json(cache_path, rows)
        return catalog, arrays

    for shard, entry, offset, end in rows:
        key = motion_key(entry)
        catalog[key] = (shard, entry, offset, end)
        if load_arrays and (spec.id, shard) not in arrays:
            name = shards.names[shard]
            path = shards.path.parent / name / f"{spec.id}.npy"
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            expected = shards.index["shards"][name][spec.id]["frames"]
            if len(values) != expected or not 0 <= offset < end <= len(values):
                raise ValueError(f"{path}: cached clip slice disagrees with shard length")
            arrays[spec.id, shard] = values
    return catalog, arrays


def load_catalog(shards, specs, *, selection=None, load_arrays=True):
    catalogs, arrays = {}, {}
    if selection is not None:
        for spec in specs:
            catalog, robot_arrays = _load_selected_catalog(shards, spec, selection, load_arrays)
            catalogs[spec.id] = catalog
            arrays.update(robot_arrays)
        common = set.intersection(*(set(catalog) for catalog in catalogs.values()))
        return catalogs, arrays, common
    for spec in specs:
        catalog = {}
        for shard, name in enumerate(shards.names):
            entries, values = shards.read(shard, spec)
            arrays[spec.id, shard] = values
            offset = 0
            for entry in entries:
                end = offset + entry["length_50hz"]
                key = motion_key(entry)
                if key in catalog or end - offset < 2:
                    raise ValueError(f"{spec.id}/{name}: duplicate or empty motion {key}")
                catalog[key] = (shard, entry, offset, end)
                offset = end
        if shards.host_cache is not None and (shards.host_cache / f"{spec.id}.npy").is_file():
            chunks = [arrays[spec.id, shard] for shard in range(len(shards.names))]
            bank = shards._host_bank(spec.id, chunks)
            start = 0
            for shard, chunk in enumerate(chunks):
                end = start + len(chunk)
                arrays[spec.id, shard] = bank[start:end]
                start = end
        catalogs[spec.id] = catalog
    common = set.intersection(*(set(catalog) for catalog in catalogs.values()))
    return catalogs, arrays, common


def make_batches(catalog, max_clips, max_frames, *, pad_ratio=1.2):
    items = sorted(catalog.values(), key=lambda clip: (clip[3] - clip[2], motion_key(clip[1])))
    return split_batches(items, max_clips, max_frames, pad_ratio=pad_ratio)


def split_batches(items, max_clips, max_frames, *, pad_ratio=1.2):
    # Bound the reference cache and keep the padding between clips small.
    batch, frames = [], 0
    for item in items:
        length = item[3] - item[2]
        if batch and (len(batch) == max_clips or frames + length > max_frames
                      or (pad_ratio is not None and length * (len(batch) + 1) > pad_ratio * (frames + length))):
            yield batch
            batch, frames = [], 0
        batch.append(item)
        frames += length
    if batch:
        yield batch


def read_packed_rollout(arrays, robot_id, chunk):
    sample = arrays[robot_id, chunk[0][0]]
    slices = []
    offset = 0
    for shard, _, start, end in chunk:
        slices.append((shard, start, end, offset))
        offset += end - start
    values = np.empty((offset, *sample.shape[1:]), dtype=sample.dtype)
    # Read the memory maps in file order while retaining the rollout's clip order.
    for shard, start, end, offset in sorted(slices):
        values[offset:offset + end - start] = arrays[robot_id, shard][start:end]
    return values


def release_rollout_memory(device):
    import warp as wp

    torch.cuda.empty_cache()
    warp_device = str(device)
    if wp.is_mempool_enabled(warp_device):
        threshold = wp.get_mempool_release_threshold(warp_device)
        try:
            wp.set_mempool_release_threshold(warp_device, 0)
            wp.synchronize_device(warp_device)
        finally:
            wp.set_mempool_release_threshold(warp_device, threshold)


class KeypointTrackingScore(RobotMDP):
    """The upstream 14-body scorer with native joints and the homologous torso anchor."""

    max_step_reward = R_MAX

    def __init__(self, spec, motion, device, **observation):
        super().__init__(spec, motion, device, **observation)
        self.pad = NUM_JOINTS - spec.J
        torso = spec.tracked.index(spec.style_bodies[0])
        if self.pad < 0 or len(spec.tracked) < NUM_BODIES or torso >= NUM_BODIES:
            raise ValueError(f"{spec.id}: cannot map to the keypoint scoring layout")
        order = list(range(NUM_BODIES))
        order[ANCHOR_IDX], order[torso] = order[torso], order[ANCHOR_IDX]
        self.body_order = torch.tensor(order, device=device)
        self.limits = F.pad(torch.stack((self.soft_lo, self.soft_hi), dim=-1), (0, 0, 0, self.pad))
        self.reference = torch.empty((motion.num_frames, STATE_DIM), device=device)
        for frames in torch.arange(motion.num_frames, device=device).split(4096):
            self.reference[frames] = self.pack(motion.ref_state(frames), motion.body_state(frames))
        self.done = None

    def pack(self, state, body):
        pos, rot, vel, omega = body
        # Zero positions and zero limits make the summed joint penalty native.
        return join_state(StateParts(
            F.pad(state[4], (0, self.pad)), F.pad(state[5], (0, self.pad)),
            pos.index_select(-2, self.body_order), mat_to_quat(rot.index_select(-3, self.body_order)),
            vel.index_select(-2, self.body_order), omega.index_select(-2, self.body_order),
        ))

    def reward(self, state, frames, action, previous_action, terms=False):
        current = self.pack(state, self.kin.forward(*state))
        reference = self.reference[frames]
        reward, details = tracking_reward(current, reference, action, previous_action, self.limits)
        self.done = hard_termination(current, reference)
        return (reward, details) if terms else reward

    def termination(self, state, frames):
        return self.done


class PairedScore(KeypointTrackingScore):
    """Evaluate the training reward and its own termination on the same states."""

    def reward(self, state, frames, action, previous_action, terms=False):
        self.uni_reward = RobotMDP.reward(self, state, frames, action, previous_action)
        return super().reward(state, frames, action, previous_action, terms=terms)

    def termination(self, state, frames):
        self.uni_done = RobotMDP.termination(self, state, frames)
        return super().termination(state, frames)


SCORERS = {
    "tracking": MotionTrackingScore,
    "keypoint": KeypointTrackingScore,
    "training": RobotMDP,
    "paired": PairedScore,
    # Keep the previous names for users continuing saved evaluation batches.
    "morphmimic": KeypointTrackingScore,
    "supermimic": RobotMDP,
    "hybrid_supermimic": MotionTrackingScore,
    "both": PairedScore,
}
PAIRED_METRICS = {
    "paired": ("keypoint", "training"),
    "both": ("morphmimic", "supermimic"),
}


def read_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


@torch.inference_mode()
def score_rollouts(spec, slots, morph, robot, policy, config, device, entries, values, *, mdp_type,
                   push_speed=None, recovery_rows=None, tracking_rows=None, controller=None):
    motion = SeedLibrary(spec, entries, device, "float32", packed=values)
    training = config["training"]
    mdp = mdp_type.from_training(spec, motion, device, training)
    target_steps = motion.clip_len - 1
    cap = max(row["length_50hz"] - 1 for row in entries)
    hybrid = mdp_type is MotionTrackingScore
    if hybrid:
        if len(spec.tracked) < MotionTrackingScore.num_bodies or spec.tracked[0] != spec.root_body:
            raise ValueError(f"{spec.id}: expected 14 tracking bodies starting with the root")
        set_benchmark_foot_friction(spec)
    backend = "mjwarp" if device.type == "cuda" else "mujoco"
    sim = dict(config["sim"], backend=backend, lie_down_reset_prob=0, max_episode_steps=cap,
               friction=(1., 1.), floor_friction=1.0, zero_offset=0., com_offset=0.,
               wrist_payload=0., per_world_randomization=False)
    if controller is not None:
        sim.update(action_clip=float("inf"), actuator_order=controller.actuator_order)
    env = RobotEnv(spec, mdp, len(entries), sim, device)
    if hybrid:
        # MJLab clips only the reference positions written at reset.
        env.q_lo, env.q_hi = mdp.soft_lo, mdp.soft_hi
    paired = mdp_type is PairedScore
    active = torch.ones((2 if paired else 1, len(entries)), device=device, dtype=torch.bool)
    env.reset(active[0], motion.clip_start, torch.zeros_like(active[0]), randomize=False)
    completed = torch.zeros_like(active)
    steps = torch.zeros_like(active, dtype=torch.long)
    reward_sums = torch.zeros_like(active, dtype=torch.float64)
    if tracking_rows is not None:
        error_sums = reward_sums.new_zeros((len(entries), len(TRACKING_ERRORS)))
    history = None
    if controller is None:
        morph = morph.expand(len(entries), -1)
        mask = slots.mask.expand(len(entries), -1)
    else:
        controller.reset()
    push_times = ()
    if push_speed is not None:
        times, directions = zip(*(push_plan(entry) for entry in entries), strict=True)
        push_times = set(times)
        push_steps = torch.tensor(times, device=device)
        push_delta = push_speed * torch.tensor(directions, device=device, dtype=env.qvel.dtype)
    recovery = PushRecovery(push_steps, target_steps) if recovery_rows is not None else None
    recovery_start, recovery_end = (min(push_times), max(push_times) + RECOVERY_STEPS) if recovery else (0, 0)
    rollout_cap = max(cap, recovery_end)
    for step in range(rollout_cap):
        if step in push_times:
            pushed = active[0] & (push_steps == step)
            if recovery:
                recovery.record_push(env, mdp, pushed)
            env.add_root_velocity_xy(push_delta * pushed[:, None], pushed)
        if controller is None:
            history, goal = observations(env, mdp, history, training["history_frames"], training["goal_frames"])
            action = slots.unpack(policy(slots.observation(history), slots.actor_goal(goal), morph, mask, robot))
        else:
            action = controller.action(env)
        advancing = active.any(dim=0) if paired else active[0]
        if recovery:
            observing = recovery.observing(step)
            advancing = advancing | observing
        transition = env.step(action.masked_fill(~advancing[:, None], 0), auto_reset=False)
        if tracking_rows is not None:
            errors = mdp.tracking_errors(unflatten_state(transition["s1"]), env.f)
            error_sums += torch.where(active[0, :, None], errors, 0.)
        if recovery_start <= step < recovery_end:
            recovery.update(mdp, transition["s1"], env.f, step, observing)
        reward, terminated = transition["r"], transition["terminated"]
        if paired:
            reward = torch.stack((reward, mdp.uni_reward))
            terminated = torch.stack((terminated, mdp.uni_done))
        reward_sums += torch.where(active, reward, 0)
        steps += active
        alive = active & ~terminated
        completed |= alive & transition["truncated"] & (steps == target_steps)
        active = alive & ~transition["truncated"]
        if (step + 1) % 32 == 0 and not advancing.any():
            break
    if active.any():
        raise RuntimeError("Some references did not reach termination or the final frame")
    if recovery:
        recovery_rows.extend(recovery.rows())
    if tracking_rows is not None:
        tracking_rows.extend(dict(zip(TRACKING_ERRORS, row, strict=True))
                             for row in (error_sums / steps[0, :, None]).tolist())
    return [list(zip(n, r, done, strict=True)) for n, r, done in
            zip(steps.tolist(), reward_sums.tolist(), completed.tolist(), strict=True)]


def score_batch(spec, slots, morph, robot, policy, config, device, entries, values, *, mdp_type=KeypointTrackingScore):
    return score_rollouts(spec, slots, morph, robot, policy, config, device, entries, values,
                          mdp_type=mdp_type)[0]


def metric_names(metric):
    return PAIRED_METRICS.get(metric, (metric,))


def score_rows(entries, results, common, metric, *, push_speed=None):
    rows = []
    for entry, rollouts in zip(entries, zip(*results, strict=True), strict=True):
        tag, variant = motion_key(entry)
        planned = entry["length_50hz"] - 1
        scores = {}
        for name, (steps, reward, done) in zip(metric_names(metric), rollouts, strict=True):
            if not 0 < steps <= planned or (done and steps != planned):
                raise ValueError(f"Invalid execution length for {tag}/{variant}/{name}")
            scores[name] = dict(steps=steps, completed=done,
                                normalized_return=reward / (SCORERS[name].max_step_reward * planned))
        row = dict(source_clip_id=tag, source_variant=variant,
                   target_steps=planned, common=(tag, variant) in common)
        if metric in PAIRED_METRICS:
            row["scores"] = scores
        else:
            row.update(scores[metric])
        if push_speed is not None:
            step, direction = push_plan(entry)
            row.update(push_step=step, push_direction_xy=direction, push_applied=row["steps"] > step)
        rows.append(row)
    return rows


def worker(rank, checkpoint, output, max_clips, max_frames, metric, common_only, robot_ids,
           rollout_clips, rollout_frames, clip_keys=None, device_type="cuda", live_workers=0,
           largest_batches_first=False, robot_rollout_budgets=None, exclude_head_tracking=False,
           push_speed=None, measure_recovery=False, epa_horizon=None, tracking_errors=False, g1_bundle=None):
    use_cuda = device_type == "cuda"
    device = torch.device("cuda", rank) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(device)
        torch.set_num_threads(2)
    label = f"GPU {rank}" if use_cuda else "CPU"
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    state = read_checkpoint(checkpoint)
    cfg = state["config"]
    if exclude_head_tracking:
        cfg["sim"] = dict(cfg["sim"], exclude_head_tracking=True)
    if epa_horizon is not None:
        cfg["sim"] = dict(cfg["sim"], epa_horizon=epa_horizon)
    _, specs, maps, morphs, policy, _ = models_from_checkpoint(state, include_world=False, eval_device=device)
    policy.to(device)
    maps = [SlotMap(spec, slots.names, device, sensor_only=slots.sensor_only)
            for spec, slots in zip(specs, maps, strict=True)]
    morphs = [morph.to(device) for morph in morphs]
    controller = None
    if g1_bundle is not None:
        from .g1_sim2sim import BundleController
        index = next(i for i, spec in enumerate(specs) if spec.id == "g1")
        controller = BundleController(g1_bundle, specs[index], device)
        specs[index] = controller.spec
    dataset = cfg["dataset"]
    shards = SeedShards(project_path(dataset["packed_index"]), [spec.id for spec in specs],
                       shards_per_batch=dataset.get("shards_per_batch", 1),
                       host_packed=dataset.get("host_packed", False) and not dataset.get("shared_lie_resets", False))
    catalogs, arrays, common = load_catalog(shards, specs, selection=clip_keys)
    selection = common if common_only else clip_keys
    if selection is not None:
        catalogs = {robot: {key: catalogs[robot][key] for key in selection} for robot in robot_ids}
    pad_ratio = None if (clip_keys is not None and use_cuda) else 1.2
    # Keep checkpoint indices for the policy's per-robot normalizers.
    tasks = [(robot, i, batch) for robot, spec in enumerate(specs) if spec.id in robot_ids
             for i, batch in enumerate(make_batches(catalogs[spec.id], max_clips, max_frames, pad_ratio=pad_ratio))]
    if largest_batches_first:
        tasks.sort(key=lambda task: len(task[2]), reverse=True)
    else:
        tasks.sort(key=lambda task: task[2][-1][3] - task[2][-1][2], reverse=True)
    if live_workers and not largest_batches_first:
        # Publish a small result from each worker before starting the slowest batches.
        tasks = tasks[-live_workers:][::-1] + tasks[:-live_workers]
    print(f"{label} | {len(tasks)} batches | {len(common):,} common motions", flush=True)
    for robot, number, batch in tasks:
        spec = specs[robot]
        batch_name = f"{spec.id}_{number:04d}"
        path = output / "batches" / f"{batch_name}.json"
        with (output / "claims" / batch_name).open("a") as claim:
            try:
                fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if path.exists():
                continue
            entries = [row for _, row, _, _ in batch]
            partial = output / "partials" / path.name
            rows = json.loads(partial.read_bytes()) if partial.exists() else []
            if [motion_key(row) for row in rows] != [motion_key(e) for e in entries[:len(rows)]]:
                raise ValueError(f"Partial results do not match batch {batch_name}")
            frames = sum(row["length_50hz"] for row in entries)
            tick = perf_counter()
            print(f"{label} | start {batch_name} | {len(entries):,} clips | {frames:,} frames", flush=True)
            budget = (robot_rollout_budgets or {}).get(spec.id, (rollout_clips, rollout_frames))
            for chunk in split_batches(batch[len(rows):], *budget, pad_ratio=pad_ratio):
                chunk_entries = [row for _, row, _, _ in chunk]
                values = read_packed_rollout(arrays, spec.id, chunk)
                print(f"{label} | rollout {batch_name} | {len(chunk):,} envs | {len(values):,} reference frames",
                      flush=True)
                recovery_rows = [] if measure_recovery else None
                tracking_rows = [] if tracking_errors else None
                chunk_result = score_rollouts(spec, maps[robot], morphs[robot], robot, policy, cfg, device,
                                              chunk_entries, values, mdp_type=SCORERS[metric],
                                              push_speed=push_speed, recovery_rows=recovery_rows,
                                              tracking_rows=tracking_rows, controller=controller)
                scored = score_rows(chunk_entries, chunk_result, common, metric, push_speed=push_speed)
                if recovery_rows is not None:
                    for row, recovery in zip(scored, recovery_rows, strict=True):
                        row.update(recovery)
                if tracking_rows is not None:
                    for row, errors in zip(scored, tracking_rows, strict=True):
                        row["tracking_errors"] = errors
                rows.extend(scored)
                if live_workers and len(rows) < len(batch):
                    save_json(partial, rows)
                if use_cuda:
                    release_rollout_memory(device)
                if len(chunk) < len(batch):
                    print(f"{label} | {batch_name} | evaluated {len(rows):,}/{len(entries):,} clips",
                          flush=True)
            save_json(path, rows)
            partial.unlink(missing_ok=True)
            print(f"{label} | saved {batch_name} | {len(rows):,} clips | {perf_counter() - tick:.1f} s", flush=True)


def summarize(rows, metric=None):
    clips = len(rows)
    scores = [row["scores"][metric] for row in rows] if metric else rows
    completed = sum(score["completed"] for score in scores)
    result = dict(clips=clips, completed=completed, early_terminations=clips-completed,
                  survival_pct=100 * completed / clips,
                  mean_completion_pct=100 * fsum(score["steps"] / row["target_steps"]
                                                 for row, score in zip(rows, scores, strict=True)) / clips,
                  mean_return=fsum(score["normalized_return"] for score in scores) / clips)
    if "push_applied" in rows[0]:
        result["pushed_clips"] = sum(row["push_applied"] for row in rows)
    if "fell" in rows[0]:
        result.update(recovery_totals(rows))
        times = [row["recovery_seconds"] for row in rows if row["recovered_after_fall"]]
        result["mean_recovery_seconds"] = fsum(times) / len(times) if times else None
    if "tracking_errors" in rows[0]:
        result.update(aggregate_tracking_errors(rows, "steps"))
    return result


def aggregate_tracking_errors(rows, frame_key):
    frames = sum(row[frame_key] for row in rows)
    means = {name: fsum(row["tracking_errors"][name] * row[frame_key] for row in rows) / frames
             if frames else None for name in TRACKING_ERRORS}
    return dict(tracking_error_frames=frames, tracking_errors=means)


def recovery_totals(rows):
    counts = {name: sum(row[name] for row in rows) for name in
              ("upright_at_push", "fell", "recovered_after_fall", "recovered_before_reference_end")}
    falls, recovered = counts["fell"], counts["recovered_after_fall"]
    counts["not_recovered_after_fall"] = falls - recovered
    counts["recovery_rate_pct"] = 100 * recovered / falls if falls else None
    return counts


def save_progress(output, metadata, metric, batches, status):
    names = metric_names(metric)
    for path in sorted((output / "batches").glob("*.json")):
        if path not in batches:
            rows = json.loads(path.read_bytes())
            batches[path] = {name: summarize(rows, name if metric in PAIRED_METRICS else None) for name in names}

    current = dict(batches)
    for partial in (output / "partials").glob("*.json"):
        final = output / "batches" / partial.name
        if final in current:
            continue
        try:
            rows = json.loads(partial.read_bytes())
        except FileNotFoundError:
            # The worker finished and published the full batch during this read.
            rows = json.loads(final.read_bytes())
        current[final] = {name: summarize(rows, name if metric in PAIRED_METRICS else None) for name in names}

    robots = {}
    for robot, total in metadata["corpus_clips"].items():
        parts = [scores for path, scores in current.items() if path.stem.rsplit("_", 1)[0] == robot]
        saved = sum(path.stem.rsplit("_", 1)[0] == robot for path in batches)
        evaluated = sum(part[names[0]]["clips"] for part in parts)
        metrics = {}
        for name in names:
            scores = [part[name] for part in parts]
            completed = sum(score["completed"] for score in scores)
            metrics[name] = dict(
                completed=completed, early_terminations=evaluated - completed,
                survival_pct=100 * completed / evaluated if evaluated else None,
                mean_completion_pct=fsum(s["mean_completion_pct"] * s["clips"] for s in scores) / evaluated
                if evaluated else None,
                mean_return=fsum(s["mean_return"] * s["clips"] for s in scores) / evaluated if evaluated else None,
            )
            if "push" in metadata:
                metrics[name]["pushed_clips"] = sum(score["pushed_clips"] for score in scores)
            if "recovery" in metadata:
                metrics[name].update(recovery_totals(scores))
                recovered = metrics[name]["recovered_after_fall"]
                metrics[name]["mean_recovery_seconds"] = fsum(
                    s["mean_recovery_seconds"] * s["recovered_after_fall"]
                    for s in scores if s["recovered_after_fall"]) / recovered if recovered else None
            if "tracking_errors" in metadata:
                metrics[name].update(aggregate_tracking_errors(scores, "tracking_error_frames"))
        robots[robot] = dict(total_clips=total, evaluated_clips=evaluated,
                             progress_pct=100 * evaluated / total, batches_saved=saved, metrics=metrics)
    save_json(output / "progress.json", dict(
        checkpoint_iteration=metadata["checkpoint_iteration"], status=status,
        updated_at=datetime.now(timezone.utc).isoformat(), robots=robots,
    ), indent=2)


def finish(run, output, metadata, metric, common_only):
    selected = "clip_list_sha256" in metadata
    subsets = ("selected",) if selected else ("common",) if common_only else ("full", "common")
    statistics = {name: {subset: {} for subset in subsets} for name in metric_names(metric)}
    common_sets = []
    for robot, expected in metadata["corpus_clips"].items():
        rows = [row for path in sorted((output / "batches").glob(f"{robot}_*.json"))
                for row in json.loads(path.read_bytes())]
        if len(rows) != expected or len({motion_key(row) for row in rows}) != expected:
            raise ValueError(f"{robot}: expected {expected} distinct clips, got {len(rows)} scores")
        common = [row for row in rows if row["common"]]
        if common_only and len(common) != expected:
            raise ValueError(f"{robot}: the common evaluation contains unrelated motions")
        common_sets.append({motion_key(row) for row in common})
        for name, by_subset in statistics.items():
            head = name if metric in PAIRED_METRICS else None
            for subset in subsets:
                by_subset[subset][robot] = summarize(common if subset == "common" else rows, head)
    if any(keys != common_sets[0] for keys in common_sets[1:]):
        raise ValueError("Common clip identities differ across robots")
    report = dict(metadata, metrics=statistics) if metric in PAIRED_METRICS else dict(metadata, **statistics[metric])
    save_json(output / "summary.json", report, indent=2)
    backend_suffix = "_no_head" if metadata.get("exclude_head_tracking") else ""
    if metadata.get("simulator") == "MuJoCo CPU":
        backend_suffix += "_cpu"
    if "push" in metadata:
        backend_suffix += f"_push_{metadata['push']['speed_m_s']}mps"
    if "recovery" in metadata:
        backend_suffix += "_recovery"
    with SummaryWriter(log_dir=str(run / "tensorboard")) as writer:
        for name, by_subset in statistics.items():
            prefix = (f"eval/seed_{metric}{backend_suffix}/{name}" if metric in PAIRED_METRICS
                      else f"eval/seed_{name}{backend_suffix}")
            for subset, by_robot in by_subset.items():
                print(f"{name} {subset} | {'Robot':<8} {'Clips':>8} {'Survival (%)':>14} "
                      f"{'Completion (%)':>15} {'Mean return':>12}")
                for robot, row in by_robot.items():
                    for field in ("survival_pct", "mean_completion_pct", "mean_return"):
                        writer.add_scalar(f"{prefix}/{subset}/{robot}/{field}", row[field],
                                          metadata["checkpoint_iteration"])
                    for field, value in row.get("tracking_errors", {}).items():
                        writer.add_scalar(f"{prefix}/{subset}/{robot}/{field}", value,
                                          metadata["checkpoint_iteration"])
                    print(f"{robot:<8} {row['clips']:>8,} {row['survival_pct']:>14.4f} "
                          f"{row['mean_completion_pct']:>15.4f} {row['mean_return']:>12.4f}", flush=True)
    print(f"Saved {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                        help="Use MuJoCo on CPU or MuJoCo Warp on all visible GPUs")
    parser.add_argument("--iteration", type=int, help="Evaluate this archived iteration. Default: latest checkpoint.")
    parser.add_argument("--robot", metavar="ID",
                        help="Evaluate one checkpoint robot, for example g1, roban, or t800. Default: all.")
    parser.add_argument("--max-clips", type=int, default=4096)
    parser.add_argument("--max-frames", type=int, default=1050000)
    parser.add_argument("--rollout-clips", type=int,
                        help="Cap simultaneous clips without changing saved batch boundaries.")
    parser.add_argument("--rollout-frames", type=int,
                        help="Cap reference frames per simulation chunk without changing saved batch boundaries.")
    parser.add_argument("--robot-rollout-budget", metavar=("ID", "CLIPS", "FRAMES"), nargs=3,
                        action="append", default=[], help="Override the rollout limits for one robot.")
    parser.add_argument("--metric", choices=SCORERS, default="tracking",
                        metavar="{tracking,keypoint,training,paired}", help="Scoring protocol. Default: tracking.")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--common-only", action="store_true", help="Evaluate the intersection of the robot libraries")
    scope.add_argument("--clip-list", type=Path,
                       help="Evaluate exactly these local source_clip_id values from a JSON array")
    parser.add_argument("--progress-json", action="store_true", help="Write live aggregate scores to progress.json")
    parser.add_argument("--exclude-head-tracking", action="store_true",
                        help="Exclude head and neck bodies from tracking scores without changing policy actions.")
    parser.add_argument("--largest-batches-first", action="store_true",
                        help="Run the batches with the most clips first without changing saved batch boundaries.")
    parser.add_argument("--push-speed", type=float, metavar="M/S",
                        help="Apply one horizontal velocity impulse per clip in tracking evaluation.")
    parser.add_argument("--measure-recovery", action="store_true",
                        help="Continue rollouts after tracking failure to measure falls and recovery.")
    parser.add_argument("--epa-horizon", type=int, help="Override the MJWarp collision solver EPA horizon.")
    parser.add_argument("--tracking-errors", action="store_true",
                        help="Report the ten motion-tracking errors.")
    parser.add_argument("--g1-sim2sim-bundle", type=Path,
                        help="Evaluate the supplied 320k G1 ONNX/controller using this run's SEED catalog.")
    args = parser.parse_args()
    limits = (args.max_clips, args.max_frames, args.rollout_clips, args.rollout_frames)
    if any(limit is not None and limit < 1 for limit in limits):
        parser.error("Batch limits must be positive")
    if args.iteration is not None and args.iteration < 1:
        parser.error("--iteration must be positive")
    tracking = SCORERS[args.metric] is MotionTrackingScore
    if args.push_speed is not None and (not tracking or
                                       not isfinite(args.push_speed) or args.push_speed <= 0):
        parser.error("--push-speed requires --metric tracking and a positive finite speed")
    if args.measure_recovery and args.push_speed is None:
        parser.error("--measure-recovery requires --push-speed")
    if args.tracking_errors and not tracking:
        parser.error("--tracking-errors requires --metric tracking")
    if args.g1_sim2sim_bundle is not None and (args.robot != "g1" or not tracking):
        parser.error("--g1-sim2sim-bundle requires --robot g1 --metric tracking")
    if args.epa_horizon is not None and (args.device != "cuda" or args.epa_horizon < 1):
        parser.error("--epa-horizon requires CUDA and a positive horizon")
    use_cuda = args.device == "cuda"
    processes = torch.cuda.device_count() if use_cuda else 1
    if not processes:
        parser.error("Expose a CUDA GPU for MJWarp or select --device cpu")
    run = args.run.resolve()
    source = (run / "checkpoint.pt" if args.iteration is None
              else run / "checkpoints" / f"iter_{args.iteration:06d}.pt")
    if not source.is_file():
        parser.error(f"Checkpoint does not exist: {source}")
    state = read_checkpoint(source)
    iteration = state["iteration"]
    if args.iteration is not None and iteration != args.iteration:
        parser.error(f"{source} contains iteration {iteration}, expected {args.iteration}")
    checkpoint = run / "checkpoints" / f"iter_{iteration:06d}.pt"
    if not checkpoint.is_file() or not source.samefile(checkpoint):
        parser.error("Wait for the latest checkpoint to be archived before evaluating")
    cfg = state["config"]
    exclude_head_tracking = args.exclude_head_tracking or cfg["sim"].get("exclude_head_tracking", False)
    if cfg["sim"]["ctrl_dt"] != DT:
        parser.error("Expected a 50 Hz evaluation interval")
    robot_ids = [robot["id"] for robot in cfg["robots"]]
    if args.robot is not None and args.robot not in robot_ids:
        parser.error(f"--robot must be one of {', '.join(robot_ids)}")
    evaluated_ids = (args.robot,) if args.robot is not None else tuple(robot_ids)
    robot_rollout_budgets = {}
    for robot, clips, frames in args.robot_rollout_budget:
        if robot not in evaluated_ids or robot in robot_rollout_budgets:
            parser.error(f"Invalid or duplicate robot in --robot-rollout-budget: {robot}")
        try:
            budget = (int(clips), int(frames))
        except ValueError:
            parser.error("Robot rollout limits must be positive integers")
        if min(budget) < 1:
            parser.error("Robot rollout limits must be positive integers")
        robot_rollout_budgets[robot] = budget
    data = SeedShards(project_path(cfg["dataset"]["packed_index"]), robot_ids)
    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    protocols = dict(
        tracking="Full-motion tracking reward and pelvis height/tilt termination; entire-reference normalization",
        keypoint="Keypoint tracking reward and hard termination; entire-reference normalization",
        training="Training reward and root termination; entire-reference normalization",
        supermimic="Uni-SuperMimic training reward and root termination; entire-reference normalization",
        morphmimic="MorphMimic tracking_reward and hard_termination; entire-reference normalization",
        hybrid_supermimic="HybridRobotics SuperMimic tracking reward (5fb9229), "
                         "MJLab pelvis height/tilt termination (379c55e); entire-reference normalization",
    )
    counts = {robot: sum(shard[robot]["clips"] for shard in data.index["shards"].values())
              for robot in evaluated_ids}
    if args.common_only:
        common_count = len(load_catalog(data, [SimpleNamespace(id=robot) for robot in robot_ids])[2])
        counts = dict.fromkeys(evaluated_ids, common_count)
    clip_keys, clip_list_sha = None, None
    if args.clip_list:
        try:
            clip_keys, clip_list_sha = read_clip_list(args.clip_list)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        catalogs = load_catalog(data, [SimpleNamespace(id=robot) for robot in evaluated_ids],
                                selection=clip_keys, load_arrays=False)[0]
        for robot, catalog in catalogs.items():
            missing = clip_keys.difference(catalog)
            if missing:
                parser.error(f"{robot}: {len(missing)} requested clips are unavailable, for example {min(missing)}")
        counts = dict.fromkeys(evaluated_ids, len(clip_keys))
    scoring = ({name: protocols[name] for name in metric_names(args.metric)}
               if args.metric in PAIRED_METRICS else protocols[args.metric])
    metadata = dict(
        checkpoint=str(checkpoint), checkpoint_sha256=digest, checkpoint_iteration=iteration,
        dataset_sha256=state["manifest_sha256"],
        corpus_clips=counts,
        actor="EMA", simulator="MuJoCo Warp" if use_cuda else "MuJoCo CPU", floor_friction=1., dtype="float32",
        protocol=scoring,
        max_clips=args.max_clips, max_frames=args.max_frames,
    )
    if cfg["training"].get("uni_aligned", False):
        metadata["policy_matmul_dtype"] = "bfloat16" if use_cuda and cfg["world_model"]["amp"] == "bf16" else "float32"
    suffix = "_common" if args.common_only else ""
    if clip_list_sha:
        metadata["clip_list_sha256"] = clip_list_sha
        suffix += f"_list_{clip_list_sha[:12]}"
    if exclude_head_tracking:
        metadata["exclude_head_tracking"] = True
        suffix += "_no_head"
    if args.robot is not None:
        suffix += f"_{args.robot}"
    if args.push_speed is not None:
        metadata["push"] = dict(speed_m_s=args.push_speed, step=PUSH_STEP,
                                timing="before control step, capped at the last step of short clips",
                                direction="one of four horizontal world directions, fixed by clip ID and variant")
        suffix += f"_push_{args.push_speed}mps"
    if args.measure_recovery:
        metadata["recovery"] = dict(window_steps=RECOVERY_STEPS, first_fall_only=True,
                                    eligibility="robot and reference upright and height difference <= 0.15 m at push",
                                    fall="5 consecutive steps > 0.25 m below upright reference and tilt cosine < 0.5",
                                    recovered="15 consecutive steps with tilt cosine > 0.85, height error <= 0.15 m "
                                              "and heading-aligned mean body position error < 0.06 m",
                                    post_reference="hold the last reference frame")
        suffix += "_recovery"
    if args.epa_horizon is not None:
        metadata["epa_horizon"] = args.epa_horizon
        suffix += f"_epa{args.epa_horizon}"
    if args.tracking_errors:
        metadata["tracking_errors"] = dict(
            source="MJLab MotionCommand._update_metrics",
            aggregation="mean across executed frames through first termination",
            units=dict(zip(TRACKING_ERRORS, ("m", "rad", "m/s", "rad/s", "m", "rad", "m/s", "rad/s",
                                             "rad (joint vector L2)", "rad/s (joint vector L2)"), strict=True)),
        )
        suffix += "_tracking_errors"
    if not use_cuda:
        suffix += "_cpu"
    if args.g1_sim2sim_bundle is not None:
        bundle = args.g1_sim2sim_bundle.resolve()
        metadata["seed_catalog_checkpoint"] = str(checkpoint)
        model = bundle / "policy.onnx"
        with model.open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        metadata.update(checkpoint=str(model), checkpoint_sha256=digest, checkpoint_iteration=320000,
                        actor="uploaded 320k G1 Actor, 2 s gyroscope heading feedback", policy_matmul_dtype="float32")
        metadata["sim2sim_bundle"] = str(bundle)
        metadata["bundle_inputs_sha256"] = {}
        for name in ("controller.py", "interface.json", "model/scene.xml"):
            with (bundle / name).open("rb") as file:
                metadata["bundle_inputs_sha256"][name] = hashlib.file_digest(file, "sha256").hexdigest()
        iteration = 320000
        run = bundle.parent
    output = run / f"eval_seed_{args.metric}" / f"iter_{iteration:06d}{suffix}"
    for directory in ("batches", "claims", "partials"):
        (output / directory).mkdir(exist_ok=True, parents=True)
    job = output / "evaluation.json"
    if job.exists() and json.loads(job.read_bytes()) != metadata:
        parser.error(f"Evaluation inputs differ from the existing batches in {output}")
    save_json(job, metadata, indent=2)
    label = f"{processes} GPU(s)" if use_cuda else "CPU"
    print(f"Checkpoint {iteration} | {metadata['corpus_clips']} | {label}", flush=True)
    batches = {}
    if args.progress_json:
        save_progress(output, metadata, args.metric, batches, "running")
    try:
        workers = spawn(worker, args=(checkpoint, output, args.max_clips, args.max_frames, args.metric,
                                      args.common_only, evaluated_ids, args.rollout_clips or args.max_clips,
                                      args.rollout_frames or args.max_frames, clip_keys, args.device,
                                      processes if args.progress_json else 0, args.largest_batches_first,
                                      robot_rollout_budgets, exclude_head_tracking, args.push_speed,
                                      args.measure_recovery, args.epa_horizon, args.tracking_errors,
                                      args.g1_sim2sim_bundle.resolve() if args.g1_sim2sim_bundle else None),
                        nprocs=processes, join=not args.progress_json)
        if args.progress_json:
            while not workers.join(timeout=5):
                save_progress(output, metadata, args.metric, batches, "running")
        finish(run, output, metadata, args.metric, args.common_only)
    except (Exception, KeyboardInterrupt) as error:
        if args.progress_json:
            status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            save_progress(output, metadata, args.metric, batches, status)
        raise
    if args.progress_json:
        save_progress(output, metadata, args.metric, batches, "completed")


if __name__ == "__main__":
    main()
