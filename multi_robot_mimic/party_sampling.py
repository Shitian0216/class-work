"""PartyMimic Cover allocation on each robot's resident SEED batch."""

import hashlib
from pathlib import Path
import tempfile
from types import SimpleNamespace

import mujoco
import numpy as np
import torch
import torch.distributed as dist
from .geometry import quat_to_mat

from .cover import Cover, clip_features, normalize_clip_features
from .distributed_ops import broadcast_object, is_distributed, rank

from .config import project_path
from .sampling import FAIL_RESET_SHARE, MotionResetSampler


# PartyMimic's defaults for --reset_alloc lp, with --alloc_last 0.
COVER_DEFAULTS = dict(alloc_lambda=0.5, alloc_seg=16, cover_clusters=128, cover_m=8,
                      cover_cap=0.2, cover_maint=0.5, cover_decay=0.995,
                      cover_win=3000, cover_period=250)


def _smooth(trace):
    k = min(5, len(trace))
    return np.convolve(trace, np.full(k, 1 / k), mode="same")


def motion_prior_rows(spec, motion, frames):
    """The two fields used by Cover from PartyMimic tools/motion_prior.py."""
    torso, left_hand, right_hand, left_foot, right_foot = spec.style_bodies
    supports = {spec.root_body: 0.20, torso: 0.20, left_hand: 0.10, right_hand: 0.10,
                left_foot: 0.12, right_foot: 0.12}
    model = spec.model
    for native, semantic in zip(spec.joint_names, spec.semantic, strict=True):
        if "knee" in semantic:
            supports[model.body(model.jnt_bodyid[model.joint(native).id]).name] = 0.12
    ids = [model.body(name).id for name in supports]
    limit = np.array(list(supports.values()))
    root = model.body(spec.root_body).id
    data = mujoco.MjData(model)
    rows = []
    dt = 0.02
    for start, length in zip(motion.clip_start[:motion.training_clip_count].tolist(),
                             motion.clip_len[:motion.training_clip_count].tolist(), strict=True):
        if length < 2:
            rows.append((0.0, 0.0))
            continue
        clip = frames[start:start + length]
        quat = clip[:, 3:7] / np.linalg.norm(clip[:, 3:7], axis=1, keepdims=True).clip(min=1e-9)
        com_height, air = np.empty(length), np.empty(length, dtype=np.bool_)
        for i, state in enumerate(clip):
            data.qpos[:3], data.qpos[3:7] = state[:3], quat[i]
            data.qpos[spec.q_addr] = state[13:13 + spec.J]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_comPos(model, data)
            com_height[i] = data.subtree_com[root, 2]
            air[i] = np.all(data.xpos[ids, 2] >= limit)
        acceleration = _smooth(np.gradient(np.gradient(_smooth(com_height), dt), dt))
        unsupported = air & (np.abs(acceleration + 9.81) > 9.81 / 2)
        edge = slice(5, -5) if length > 20 else slice(None)
        dot = (quat[1:] * quat[:-1]).sum(1).clip(-1, 1)
        angular_speed = 2 * np.arccos(np.abs(dot)) / dt
        rows.append((unsupported[edge].mean(), np.percentile(angular_speed, 95)))
    return np.array(rows, dtype=np.float32)


def _cover_clip_features(motion, names):
    # Keep the official per-clip features and library-wide normalization. Read
    # contiguous groups of clips from the packed bank to bound host workspace.
    offset = 0
    features = []
    for lengths in motion.clip_len[:len(names)].cpu().split(512):
        frames = int(lengths.sum())
        packed = motion._packed[offset:offset + frames].to(device="cpu", dtype=torch.float32)
        offset += frames
        rotation = quat_to_mat(packed[:, 3:7])
        inputs = SimpleNamespace(
            names=range(len(lengths)), clip_len=lengths,
            clip_id=torch.repeat_interleave(torch.arange(len(lengths)), lengths, output_size=frames),
            root_p=packed[:, :3], root_gz=rotation[:, 2, 2], root_v=packed[:, 7:10],
            root_w=packed[:, 10:13], qd=packed[:, 13 + motion.kin.q_lo.numel():],
        )
        features.append(clip_features(inputs, normalize=False))
    return normalize_clip_features(torch.cat(features))


def _cached_clip_inputs(spec, motion, frame_end, names, batch_key, *, use_prior):
    model_layout = b"".join(getattr(spec.model, field).tobytes() for field in
                            ("body_pos", "body_mass", "body_ipos", "body_quat", "jnt_axis"))
    native_layout = repr((spec.root_body, spec.style_bodies, spec.joint_names, motion.ref_dtype))
    version = b"party-prior-v2" if use_prior else b"party-clip-features-v1"
    digest = hashlib.sha256(version + (batch_key + native_layout).encode() + model_layout).hexdigest()
    path = project_path(".cache/partymimic_prior") / f"{spec.id}-{digest}.npy"
    values = None
    if rank() == 0:
        if path.is_file():
            values = np.load(path, allow_pickle=False)
        else:
            print(f"Preparing PartyMimic clip features for {spec.id}, {motion.training_clip_count} clips",
                  flush=True)
            values = _cover_clip_features(motion, names).numpy()
            if use_prior:
                prior = motion_prior_rows(spec, motion, motion._packed[:frame_end].cpu().float().numpy())
                values = np.concatenate((prior, values), axis=1)
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".partial", delete=False) as temp:
                np.save(temp, values)
                temporary = Path(temp.name)
            temporary.replace(path)
    table = torch.from_numpy(broadcast_object(values))
    return (table[:, :2], table[:, 2:]) if use_prior else (None, table)


class PartyMotionSampler(MotionResetSampler):
    def __init__(self, spec, motion, envs, gamma, step_reward_max, include_ground, recipe, batch_key, *,
                 alloc_last, fail_reset=FAIL_RESET_SHARE):
        super().__init__(motion, envs, gamma, step_reward_max, include_ground,
                         prioritize_returns=alloc_last, fail_reset=fail_reset)
        recipe = recipe or COVER_DEFAULTS
        self.alloc_last = alloc_last
        self.alloc_lambda = recipe["alloc_lambda"]
        count = motion.training_clip_count
        self.frame_end = int(motion.clip_end[count - 1]) + 1
        names = [f"{clip}:{variant}" for clip, variant in motion.keys[:count]]
        prior, clip_stats = _cached_clip_inputs(spec, motion, self.frame_end, names, batch_key, use_prior=alloc_last)
        if is_distributed():
            dist.all_reduce(self.floor)
            self.floor.div_(dist.get_world_size())
        device = motion.device
        # Pass bin IDs to Cover's frame interface. Only sampled frames need
        # looking up, so no per-frame group table is resident on the GPU.
        library = SimpleNamespace(frame_bin=torch.arange(len(self.bin_start), device=device),
                                  bin_clip=self.bin_clip)
        self.cover = Cover(library, device, names, prior_rows=prior, clip_stats=clip_stats,
                           m=recipe["cover_m"], cap=recipe["cover_cap"], maint=recipe["cover_maint"],
                           decay=recipe["cover_decay"], win=recipe["cover_win"], period=recipe["cover_period"],
                           n_clusters=recipe["cover_clusters"], seg=recipe["alloc_seg"],
                           r_max=step_reward_max, floor_bins=self.floor)

    def probabilities(self, reset=None):
        base = super().probabilities(reset) if self.alloc_last else self.floor
        adaptive = self.cover.bin_probs().masked_fill(~self.valid, 0)
        total = adaptive.sum()
        adaptive = torch.where(total > 0, adaptive / total.clamp_min(1e-9), base)
        share = self.alloc_lambda
        probs = (1 - share) * base + share * adaptive
        if not self.alloc_last:
            probs = self.mix_failures(probs)
        if reset is not None:
            self.cover.record_mixed(probs)
        return probs

    def observe(self, frames, ep_step, reward, terminated, truncated, lying):
        bins = super().observe(frames, ep_step, reward, terminated, truncated, lying)
        self.cover.observe(bins, reward, terminated, ~lying & (frames < self.frame_end))

    def sync(self, *, snapshot=False):
        saved = {}
        if is_distributed():
            for key in ("fast", "slow", "N", "v", "mixed", "l_mean"):
                x = getattr(self.cover, key)
                if snapshot:
                    x = x.clone()
                dist.all_reduce(x)
                x.div_(dist.get_world_size())
                if snapshot:
                    saved[key] = x.cpu()
        return saved

    def cover_state_dict(self):
        state = {key: x.clone() for key, x in self.cover.state_dict().items()}
        state.update(self.sync(snapshot=True))
        return state

    def tick(self, iteration):
        if iteration % self.cover.period == 0:
            self.sync()
        self.cover.tick(iteration)

    def start_weight(self, frames):
        weight = self.cover.start_weight(self.frame_bins(frames))
        return torch.where(frames < self.frame_end, weight, 1.0)

    def report(self):
        return super().report() | {"priority_clusters": int((self.cover.share > 0).sum())}
