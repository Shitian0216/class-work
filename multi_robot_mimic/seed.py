"""SEED import and phase/clip indexing; 50 Hz interpolation from Uni-SuperMimic."""
from collections import defaultdict
import fcntl
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import yaml

from .seed_csv import load_csv, resample_motion
from .geometry import matvec, quat_to_mat
from .motion_library import MotionLib

from .config import project_path
from .robot import RobotKinematics, tensor

PHASES = ("locomotion", "gesture", "standing", "ground", "rise", "upright")
GROUND, RISE, UPRIGHT = (PHASES.index(s) for s in ("ground", "rise", "upright"))


def read_reference(path, spec, entry):
    """Read the named DoFs in MJCF order. RobotState NPZ uses UFO's root/DoF fields."""
    path = Path(path)
    kind = entry.get("format", spec.reference["format"])
    fps = entry.get("source_fps")
    timestamps = None
    order = entry.get("source_quat_order", spec.reference["root_quat_order"])
    source_t0 = float(entry.get("source_t0", 0))
    if kind == "seed_csv":
        if spec.id != "g1" or order != "euler_xyz_deg":
            raise ValueError("Official BONES-SEED CSV is G1 and uses xyz Euler degrees")
        if fps is None:
            raise ValueError(f"{path}: CSV requires source_fps")
        raw = load_csv(path)  # centimetres/degrees -> metres/radians; xyzw
    else:
        with np.load(path, allow_pickle=False) as data:
            if "fps" in data:
                fps_in_file = float(data["fps"].item())
                if fps is not None and not np.isclose(fps_in_file, fps):
                    raise ValueError(f"{path}: frame rate does not match manifest")
                fps = fps_in_file
            if fps is None:
                time_key = next((k for k in ("time", "timestamps") if k in data), None)
                if time_key is None:
                    raise ValueError(f"{path}: source_fps or source timestamps are required")
                timestamps = np.asarray(data[time_key], dtype=np.float64).reshape(-1)
            if fps is not None and "frame_ids" in data:
                frames = data["frame_ids"]
                if not np.array_equal(frames, np.arange(len(frames)) + round(source_t0 * fps)):
                    raise ValueError(f"{path}: non-contiguous source frames or wrong source_t0")
            if kind == "isaac_npz":
                index = spec.reference["root_body_index"]
                p, quat = data["body_pos_w"][:, index], data["body_quat_w"][:, index]
                q = data["joint_pos"]
            elif kind == "qpos_npz":
                p, quat, q = np.split(data["qpos"], (3, 7), axis=-1)
            elif kind == "robot_state":
                p, quat, q = data["root_pos"], data["root_quat"], data["dof_pos"]
            else:
                raise ValueError(f"Unknown reference format {kind}")
            key = next((k for k in ("joint_names", "robot_joint_names") if k in data), None)
            names = (tuple(n.decode() if isinstance(n, bytes) else str(n) for n in data[key])
                     if key else tuple(spec.reference.get("joint_names", ())))
            if set(names) != set(spec.joint_names) or len(names) != spec.J or q.shape[-1] != spec.J:
                raise ValueError(f"{path}: joint names are missing or inconsistent with the MJCF")
            q = q[:, [names.index(n) for n in spec.joint_names]]
            if order not in ("wxyz", "xyzw"):
                raise ValueError(f"{path}: root quaternion convention is required")
            if order == "wxyz":
                quat = quat[:, [1, 2, 3, 0]]
            raw = np.concatenate((p, quat, q), axis=-1).astype(np.float64)
    if (raw.shape[0] < 2 or raw.shape[1] != 7 + spec.J or not np.isfinite(raw).all()
            or not np.allclose(np.linalg.norm(raw[:, 3:7], axis=-1), 1, atol=2e-3)):
        raise ValueError(f"{path}: invalid SEED states")
    if timestamps is not None:
        if (len(timestamps) != len(raw) or not np.isfinite(timestamps).all()
                or (np.diff(timestamps) <= 0).any()):
            raise ValueError(f"{path}: invalid source timestamps")
        if not np.isclose(timestamps[0], source_t0, atol=1e-6):
            raise ValueError(f"{path}: source_t0 does not match the first timestamp")
        dt = np.diff(timestamps)
        if np.allclose(dt, dt[0], rtol=1e-5, atol=1e-8):
            fps = 1.0 / dt[0]
        else:
            from scipy.spatial.transform import Rotation, Slerp
            ticks = np.arange(int(np.floor((timestamps[-1]-timestamps[0])*50+1e-6))+1)
            times = np.minimum(timestamps[0]+ticks/50, timestamps[-1])
            values = np.column_stack([np.interp(times, timestamps, raw[:, k])
                                      for k in (*range(3), *range(7, raw.shape[1]))])
            quat = Slerp(timestamps, Rotation.from_quat(raw[:, 3:7]))(times).as_quat()
            raw = np.column_stack((values[:, :3], quat, values[:, 3:]))
            fps = 50
    motion = resample_motion(raw, float(fps), 50)
    return np.concatenate((motion.root_pos, motion.root_quat, motion.root_lin_vel_w,
                           motion.root_ang_vel_w, motion.joint_pos, motion.joint_vel), -1).astype(np.float32)


def _contact_geoms(spec):
    m, plane = spec.model, spec.plane
    return np.flatnonzero(
        (m.geom_bodyid != 0) &
        (((m.geom_contype & m.geom_conaffinity[plane]) != 0)
         | ((m.geom_conaffinity & m.geom_contype[plane]) != 0))
    )


def grounded_pose(spec, state, d=None):
    """Verify a matched SEED ground pose against actual MuJoCo contact geometry."""
    model = spec.model
    d = mj.MjData(model) if d is None else d
    state = state.copy()
    q = state[13:13 + spec.J]
    if np.max(np.maximum(spec.lower - q, q - spec.upper)) > 0.10:
        return None
    q[:] = np.clip(q, spec.lower, spec.upper)
    d.qpos[:7] = state[:7]
    d.qpos[spec.q_addr] = q
    d.qvel[:] = 0
    mj.mj_forward(model, d)
    distances = [mj.mj_geomDistance(model, d, spec.plane, int(g), 3.0, None)
                 for g in _contact_geoms(spec)]
    shift = -min(distances) - 0.002
    if not -0.30 < shift < 0.30:
        return None
    d.qpos[2] += shift
    mj.mj_forward(model, d)
    ground_contacts = [c for c in d.contact if spec.plane in (c.geom1, c.geom2)]
    torso_height = d.xpos[model.body(spec.style_bodies[0]).id, 2]
    if (not ground_contacts or min(c.dist for c in ground_contacts) < -0.018
            or not 0.04 < torso_height < 0.55 or d.xmat[model.body(spec.root_body).id, 8] > 0.55):
        return None
    state[2] = d.qpos[2]
    state[7:13] = 0
    state[13 + spec.J:] = 0
    return state, {"ground_contacts": len(ground_contacts), "torso_height_m": float(torso_height),
                   "ground_adjustment_m": float(shift)}


def read_manifest(path):
    path = Path(path)
    raw = json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())
    if raw["dataset"] != "seed" or raw["control_hz"] != 50:
        raise ValueError("Expected a 50 Hz SEED manifest")
    splits = defaultdict(set)
    keys = set()
    for e in raw["clips"]:
        if e["split"] not in ("train", "validation"):
            raise ValueError("Unknown dataset split")
        splits[e["source_clip_id"]].add(e["split"])
        key = (e["robot_id"], e["source_clip_id"], e.get("source_variant", "original"))
        if key in keys:
            raise ValueError(f"Duplicate clip {key}")
        keys.add(key)
    if any(len(v) > 1 for v in splits.values()):
        raise ValueError("A source clip crosses the train/validation split")
    return raw["clips"]


class SeedLibrary(MotionLib):
    """A variable-DoF reference store using upstream goal/preview/index methods."""

    def __init__(self, spec, entries, device, cache_dtype, *, packed=None, supplemental=0,
                 host_packed=False, lazy_fk=False, raw_chunks=None):
        self.device = torch.device(device)
        self.kin = RobotKinematics(spec, device)
        self.compact = False
        self.lazy_fk = lazy_fk or host_packed
        self.names = [e["source_clip_id"] for e in entries]
        self.keys = [(e["source_clip_id"], e.get("source_variant", "original")) for e in entries]
        self.source_t0 = []
        self.reset_report = []
        states, phases, lengths, lying_f, lying_s = [], [], [], [], []
        raw_ends = np.cumsum([len(chunk) for chunk in raw_chunks]) if raw_chunks is not None else None
        offset = 0
        for entry in entries:
            path = project_path(entry["file"]) if packed is None else entry["file"]
            state = (read_reference(path, spec, entry) if packed is None else
                     packed[offset:offset + entry["length_50hz"]])
            n = min(len(state), entry.get("length_50hz", len(state)))
            phase = np.full(n, -1, np.int8)
            for span in entry["phases"]:
                start, end = span["start"], span["end"]
                if not 0 <= start < end <= n or np.any(phase[start:end] != -1):
                    raise ValueError(f"{path}: invalid phase bounds")
                phase[start:end] = PHASES.index(span["stage"])
            if np.any(phase == -1):
                raise ValueError(f"{path}: phase metadata must cover every frame")
            states.append(state[:n])
            phases.append(phase)
            lengths.append(n)
            t0 = round(float(entry.get("source_t0", 0)) * 50)
            self.source_t0.append(t0)
            for f in entry.get("lie_frames", []):
                if not 0 <= f < n or phase[f] != GROUND:
                    raise ValueError(f"{path}: lie reset must start during ground phase")
                pose_frame = state[f]
                if raw_ends is not None:
                    # Ground-pose validation uses the original precision even with a compact bank.
                    frame = offset + f
                    chunk = int(raw_ends.searchsorted(frame, side="right"))
                    start = raw_ends[chunk - 1] if chunk else 0
                    pose_frame = raw_chunks[chunk][frame - start]
                result = grounded_pose(spec, pose_frame)
                if result is None:
                    raise ValueError(f"{path}: unverified lying frame {f}")
                pose, report = result
                lying_f.append(f + offset)
                lying_s.append(pose)
                self.reset_report.append({"source_clip_id": entry["source_clip_id"], "frame": f, **report})
            offset += n

        self.clip_len = tensor(lengths, device, torch.long)
        self.clip_start = self.clip_len.cumsum(0) - self.clip_len
        self.training_clip_count = len(entries) - supplemental
        self.training_clip_starts = self.clip_start[:self.training_clip_count]
        self.clip_end = self.clip_start + self.clip_len - 1
        self.num_frames = offset
        self.clip_id = torch.repeat_interleave(torch.arange(len(entries), device=device), self.clip_len,
                                               output_size=offset)
        self.phase = tensor(np.concatenate(phases), device, torch.int8)
        self.lie_frames = tensor(lying_f, device, torch.long)
        self.lie_states = tensor(lying_s, device).reshape(-1, 13 + 2 * spec.J)
        frames = torch.arange(offset, device=device)
        valid = (frames < self.clip_end[self.clip_id]) & (self.clip_id < self.training_clip_count)
        self.normal_frames = torch.where((self.phase != GROUND) & valid)[0]
        self.ground_frames = torch.where((self.phase == GROUND) & valid)[0]
        if not len(self.normal_frames):
            self.normal_frames = self.ground_frames
            self.ground_frames = frames[:0]
        self.ref_dtype = {"float16": torch.float16, "float32": torch.float32}[cache_dtype]
        values = np.concatenate(states) if packed is None else packed
        if values.shape != (offset, 13 + 2*spec.J):
            raise ValueError(f"{spec.id}: packed states and clip metadata disagree")
        if not values.flags.writeable:
            values = values.copy()
        self._packed = torch.from_numpy(values)
        self._rotation = None
        if host_packed:
            return
        self._packed = self._packed.to(device, self.ref_dtype)
        if self.lazy_fk:
            del frames, valid
            self._cache_root_features()
            return
        self._rotation = quat_to_mat(self._packed[:, 3:7].float())
        rt = self._rotation.transpose(-1, -2)
        self._root_v_local = matvec(rt, self.root_v)
        self._root_w_local = matvec(rt, self.root_w)
        self._root_gz = self._rotation[:, 2, 2]
        with torch.no_grad():
            cache = None
            for f in frames.split(4096):
                body = self.kin.forward(*self.ref_state(f))
                if cache is None:
                    cache = tuple(x.new_empty((offset, *x.shape[1:]), dtype=self.ref_dtype) for x in body)
                for dest, source in zip(cache, body, strict=True):
                    dest[f] = source.to(self.ref_dtype)
            self._body_p, self._body_R, self._body_v, self._body_w = cache

    def _cache_root_features(self):
        """Precompute the root features in blocks to bound upload-time workspace."""
        self._rotation = torch.empty((self.num_frames, 3, 3), device=self.device, dtype=torch.float32)
        self._root_v_local = self._rotation.new_empty((self.num_frames, 3))
        self._root_w_local = torch.empty_like(self._root_v_local)
        for begin in range(0, self.num_frames, 65536):
            frames = slice(begin, begin + 65536)
            state = self._packed[frames].float()
            rotation = quat_to_mat(state[:, 3:7])
            inverse = rotation.transpose(-1, -2)
            self._rotation[frames] = rotation
            self._root_v_local[frames] = matvec(inverse, state[:, 7:10])
            self._root_w_local[frames] = matvec(inverse, state[:, 10:13])
        self._root_gz = self._rotation[:, 2, 2]

    @property
    def root_p(self): return self._packed[:, :3].float()
    @property
    def root_R(self): return self._rotation
    @property
    def root_v(self): return self._packed[:, 7:10].float()
    @property
    def root_w(self): return self._packed[:, 10:13].float()
    @property
    def q(self): return self._packed[:, 13:13 + len(self.kin.q_lo)].float()
    @property
    def qd(self): return self._packed[:, 13 + len(self.kin.q_lo):].float()

    def packed_state(self, frames):
        return self._packed[frames.to(self._packed.device)].to(self.ref_dtype).to(self.device, torch.float32)

    def ref_state(self, frames):
        s = self.packed_state(frames)
        rotation = quat_to_mat(s[..., 3:7]) if self._rotation is None else self._rotation[frames]
        q, qd = s[..., 13:].chunk(2, -1)
        return s[..., :3], rotation, s[..., 7:10], s[..., 10:13], q, qd

    def body_state(self, frames):
        if self.lazy_fk:
            # PartyMimic computes tracked-body FK only for the frames being scored.
            return tuple(x.to(self.ref_dtype).float() for x in self.kin.forward(*self.ref_state(frames)))
        return tuple(x[frames].float() for x in (self._body_p, self._body_R, self._body_v, self._body_w))

    def goal(self, frames, num_frames):
        # Upstream MotionLib.goal uses full-array properties for G1. Use
        # indexed properties on large/FP16 banks to avoid repeated full casts.
        if self.ref_dtype == torch.float32 and self._rotation is not None:
            return super().goal(frames, num_frames)
        from .geometry import mat_to_6d, matmul, yaw_mat
        f = self.future_frames(frames, num_frames)
        if self._rotation is None:
            both = self.ref_state(torch.cat((frames[:, None], f), dim=1))
            current_position, current_rotation = both[0][:, 0], both[1][:, 0]
            p, rotation, v, w, q, qd = (x[:, 1:] for x in both)
            rt = rotation.transpose(-1, -2)
            local_v, local_w = matvec(rt, v), matvec(rt, w)
        else:
            p, rotation, _, _, q, qd = self.ref_state(f)
            current_position = self._packed[frames, :3].float()
            current_rotation = self._rotation[frames]
            local_v, local_w = self._root_v_local[f], self._root_w_local[f]
        heading_t = yaw_mat(current_rotation).transpose(-1, -2).unsqueeze(1)
        pos = matvec(heading_t, p - current_position.unsqueeze(1))
        orientation = mat_to_6d(matmul(heading_t, rotation))
        return torch.cat((pos, orientation, local_v, local_w, q, qd * 0.1), -1).flatten(1)


def load_seed(manifest, robot_spec, device="cpu", split="train", cache_dtype="float32"):
    entries = [e for e in read_manifest(manifest)
               if e["robot_id"] == robot_spec.id and (split == "all" or e["split"] == split)]
    if not entries:
        raise ValueError(f"No {split} SEED data for {robot_spec.id}")
    return SeedLibrary(robot_spec, entries, device, cache_dtype)


class SeedShards:
    def __init__(self, index, robot_ids, *, shared_lie_resets=False, shards_per_batch=1,
                 host_packed=False, lazy_fk=False):
        self.path = Path(index)
        index_bytes = self.path.read_bytes()
        self.index = json.loads(index_bytes)
        if (self.index.get("format"), self.index.get("split"), self.index.get("control_hz")) != (
                "seed_packed_v1", "train", 50):
            raise ValueError("Expected a packed 50 Hz SEED training index")
        self.names = sorted(self.index["shards"])
        if not self.names or any(not self.index["shards"][s].get(b, {}).get("clips")
                                 for s in self.names for b in robot_ids):
            raise ValueError("Each SEED shard must have at least one clip for each configured robot")
        if type(shards_per_batch) is not int or not 1 <= shards_per_batch <= len(self.names):
            raise ValueError("shards_per_batch must be an integer between 1 and the number of SEED shards")
        self.batches = [range(start, min(start + shards_per_batch, len(self.names)))
                        for start in range(0, len(self.names), shards_per_batch)]
        if host_packed and len(self.batches) != 1:
            raise ValueError("The shared host SEED bank must contain every shard in one batch")
        self.host_packed, self.lazy_fk = host_packed, lazy_fk
        shared_bank = host_packed or (lazy_fk and len(self.batches) == 1)
        self.host_cache = (self.path.parent / "host_cache" / hashlib.sha256(index_bytes).hexdigest()
                           if shared_bank else None)
        self.shared_lie_resets = shared_lie_resets
        self._reset_clips = {}

    def batch_name(self, batch):
        shards = self.batches[batch]
        first, last = self.names[shards[0]], self.names[shards[-1]]
        return first if first == last else f"{first}-{last}"

    def read(self, shard, robot):
        folder = self.path.parent / self.names[shard]
        metadata = (folder / f"{robot.id}.json").read_bytes()
        record = self.index["shards"][self.names[shard]][robot.id]
        if hashlib.sha256(metadata).hexdigest() != record["metadata_sha256"]:
            raise ValueError(f"{folder}: metadata for {robot.id} differs from the training index")
        values = np.load(folder / f"{robot.id}.npy", mmap_mode="r", allow_pickle=False)
        entries = json.loads(metadata)
        if len(values) != sum(row["length_50hz"] for row in entries):
            raise ValueError(f"{folder}: {robot.id} states and clip lengths disagree")
        return entries, values

    def load(self, batch, robot, device, cache_dtype, *, host_cache_dtype=None):
        entries, chunks = [], []
        for shard in self.batches[batch]:
            rows, values = self.read(shard, robot)
            entries.extend(rows)
            chunks.append(values)
        supplemental = 0
        if self.shared_lie_resets:
            if robot.id not in self._reset_clips:
                self._reset_clips[robot.id] = self._read_reset_clips(robot)
            files = {row["file"] for row in entries}
            additional = [(row, states) for row, states in self._reset_clips[robot.id] if row["file"] not in files]
            if additional:
                rows, states = zip(*additional, strict=True)
                supplemental = len(rows)
                entries.extend(rows)
                chunks.extend(states)
        if self.host_cache is not None:
            values = self._host_bank(robot.id, chunks, dtype=host_cache_dtype)
        else:
            values = chunks[0] if len(chunks) == 1 else np.concatenate(chunks)
        raw_chunks = chunks if values.dtype != chunks[0].dtype else None
        return SeedLibrary(robot, entries, device, cache_dtype, packed=values, supplemental=supplemental,
                           host_packed=self.host_packed, lazy_fk=self.lazy_fk, raw_chunks=raw_chunks)

    def _host_bank(self, robot, chunks, *, dtype=None):
        """Build one shared mmap per robot so torchrun ranks can reuse the same CPU pages."""
        source_dtype = chunks[0].dtype
        dtype = source_dtype if dtype is None else np.dtype(dtype)
        folder = self.host_cache if dtype == source_dtype else self.host_cache / dtype.name
        path = folder / f"{robot}.npy"
        shape = (sum(len(chunk) for chunk in chunks), chunks[0].shape[1])
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not path.is_file():
                partial = path.with_suffix(".partial")
                print(f"Building shared host SEED bank for {robot}: {shape[0]:,} frames", flush=True)
                bank = np.lib.format.open_memmap(partial, mode="w+", dtype=dtype, shape=shape)
                offset = 0
                for chunk in chunks:
                    bank[offset:offset + len(chunk)] = chunk
                    offset += len(chunk)
                bank.flush()
                del bank
                partial.replace(path)
        values = np.load(path, mmap_mode="c", allow_pickle=False)
        if values.shape != shape or values.dtype != dtype:
            raise ValueError(f"{path}: host SEED bank shape or dtype disagrees with the index")
        return values

    def _read_reset_clips(self, robot):
        result = []
        for i, name in enumerate(self.names):
            if not self.index["shards"][name][robot.id]["lie_resets"]:
                continue
            entries, values = self.read(i, robot)
            offset = 0
            for row in entries:
                end = offset + row["length_50hz"]
                if row["lie_frames"]:
                    result.append((row, values[offset:end].copy()))
                offset = end
        if not result:
            raise ValueError(f"{robot.id}: no verified lying resets in the packed library")
        return result
