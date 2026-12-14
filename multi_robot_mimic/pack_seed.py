"""Pack all local 50 Hz SEED robot files into deterministic training shards."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from errno import EXDEV
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from . import ROOT
from .config import load_config, project_path
from .robot import load_robot
from .seed import SeedShards, grounded_pose, read_manifest, read_reference


@lru_cache(maxsize=None)
def robot_spec(config_path, robot_id):
    cfg = load_config(config_path)
    robot = next(row for row in cfg["robots"] if row["id"] == robot_id)
    return load_robot(robot, cfg["sim"])


def phases_and_reset(spec, name, states):
    n = len(states)
    up = 1 - 2 * np.square(states[:, 4:6]).sum(axis=1)
    low = (up < 0.55) & (states[:, 2] < 0.58)
    starts = np.flatnonzero(low[:max(0, n - 32)])
    if re.search(r"(?:stand_up|get_up|rise|recover)", name) and len(starts):
        ground = next((int(k) for k in starts[::4] if grounded_pose(spec, states[k]) is not None), None)
        if ground is not None:
            upright = np.flatnonzero((up[ground + 1:] > 0.82) & (states[ground + 1:, 2] > 0.56))
            if len(upright):
                end = ground + 1 + int(upright[0])
                rise = min(ground + 10, end - 1)
                if rise > 0:
                    return [(0, rise, "ground"), (rise, end, "rise"), (end, n, "upright")], [ground]
    if low.mean() > 0.75:
        stage = "ground"
    elif re.search(r"(?:^|_)(walk|jog|jogging|run|sprint|hop|jump|crawl)(?:_|$)", name):
        stage = "locomotion"
    elif np.linalg.norm(states[:, 7:9], axis=1).mean() > 0.45:
        stage = "locomotion"
    else:
        stage = "gesture"
    return [(0, n, stage)], []


def pack_one(config_path, robot_id, folder, files, labels):
    spec = robot_spec(config_path, robot_id)
    folder.mkdir(parents=True, exist_ok=True)
    entries, rejected, states = [], [], []
    for source_id, variant, path in files:
        rel = os.path.relpath(path, ROOT)
        entry = dict(robot_id=robot_id, source_clip_id=source_id, source_variant=variant,
                     file=rel, split="train", source_fps=50, source_t0=0.0,
                     source_quat_order="euler_xyz_deg" if spec.id == "g1" else spec.reference["root_quat_order"],
                     format=spec.reference["format"])
        known = labels.get(rel)
        try:
            state = read_reference(path, spec, entry)
            if not np.isfinite(state).all():
                raise ValueError("non-finite resampled motion")
        except (OSError, ValueError, KeyError, IndexError, EOFError, BadZipFile) as err:
            rejected.append(dict(file=rel, error=str(err)))
            continue
        if known and len(state) == known["length_50hz"]:
            entry["phases"] = known["phases"]
            entry["lie_frames"] = known.get("lie_frames", [])
        else:
            spans, lies = phases_and_reset(spec, Path(source_id).name, state)
            entry["phases"] = [dict(start=lo, end=hi, stage=stage) for lo, hi, stage in spans]
            entry["lie_frames"] = lies
        entry["length_50hz"] = len(state)
        states.append(state)
        entries.append(entry)
    count = sum(len(state) for state in states)
    np.save(folder / f"{robot_id}.npy", np.concatenate(states) if states else np.empty((0, 13 + 2 * spec.J), np.float32))
    metadata = folder / f"{robot_id}.json"
    metadata.write_text(json.dumps(entries, separators=(",", ":")) + "\n")
    return robot_id, dict(files=len(files), clips=len(entries), frames=count,
                          lie_resets=sum(len(e["lie_frames"]) for e in entries),
                          metadata_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest()), rejected


def discover(specs):
    groups = {}
    for spec in specs:
        directory = project_path(spec.reference["source_dir"])
        extension = ".csv" if spec.reference["format"] == "seed_csv" else ".npz"
        for path in sorted(directory.rglob(f"*{extension}")):
            source_id = path.relative_to(directory).with_suffix("").as_posix()
            mirrored = source_id.endswith("_M")
            key = (source_id.removesuffix("_M") if mirrored else source_id, "mirrored" if mirrored else "original")
            groups.setdefault(key, {})[spec.id] = path
    if not groups:
        raise ValueError("No SEED robot files found")
    return groups


def reuse_shard(bank, shard, spec, output, files):
    report = bank.index["shards"].get(shard, {}).get(spec.id)
    if report is None or report["clips"] != len(files):
        return None
    rows, values = bank.read(bank.names.index(shard), spec)
    if values.dtype != np.float32 or values.shape != (report["frames"], 13 + 2 * spec.J):
        return None
    source = bank.path.parent / shard
    states = source / f"{spec.id}.npy"
    metadata = source / f"{spec.id}.json"
    timestamp = states.stat().st_mtime_ns
    for row, (clip, variant, path) in zip(rows, files, strict=True):
        expected = (clip, variant, os.path.relpath(path, ROOT), spec.reference["format"])
        actual = (row["source_clip_id"], row["source_variant"], row["file"], row["format"])
        if actual != expected or path.stat().st_mtime_ns > timestamp:
            return None
    output.mkdir(parents=True, exist_ok=True)
    destination = output / states.name
    try:
        destination.hardlink_to(states)
        (output / metadata.name).hardlink_to(metadata)
    except OSError as err:
        if err.errno != EXDEV:
            raise
        destination.unlink(missing_ok=True)
        return None
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="stage1/config.yaml")
    parser.add_argument("--output", type=Path, default=Path("data/seed/all_50hz"))
    parser.add_argument("--shards", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--reuse-packed", type=Path, metavar="INDEX",
                        help="Reuse matching shards for unchanged robot specs and raw motions")
    args = parser.parse_args()
    if args.shards < 1 or args.workers < 1:
        parser.error("shards and workers must be positive")
    config_path = str(Path(args.config).resolve())
    cfg = load_config(config_path)
    specs = [load_robot(r, cfg["sim"]) for r in cfg["robots"]]
    specs_by_id = {spec.id: spec for spec in specs}
    bank = SeedShards(args.reuse_packed.resolve(), []) if args.reuse_packed else None
    labels = {row["file"]: row for row in read_manifest(project_path(cfg["dataset"]["manifest"]))}
    groups = discover(specs)
    keys = sorted(groups)
    print(f"Packing {sum(map(len, groups.values()))} robot files from {len(keys)} source variants", flush=True)
    if args.shards > len(keys):
        parser.error("more shards than source variants")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    order = np.random.default_rng(80311).permutation(len(keys))
    shards = {}
    rejects = []
    reused = 0
    with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        pending = {}
        for i, indices in enumerate(np.array_split(order, args.shards)):
            shard = f"shard_{i:03d}"
            shards[shard] = {}
            jobs = {s.id: [] for s in specs}
            for k in indices:
                key = keys[k]
                for robot, path in groups[key].items():
                    jobs[robot].append((*key, path))
            for robot, files in jobs.items():
                report = (reuse_shard(bank, shard, specs_by_id[robot], output / shard, files)
                          if bank is not None else None)
                if report is not None:
                    shards[shard][robot] = report
                    reused += 1
                    continue
                task = pool.submit(pack_one, config_path, robot, output / shard, files, labels)
                pending[task] = shard
        if bank is not None:
            print(f"Reused {reused} robot shards | {len(pending)} to pack", flush=True)
        for i, task in enumerate(as_completed(pending), 1):
            robot, report, failures = task.result()
            shards[pending[task]][robot] = report
            rejects.extend(failures)
            if i % len(specs) == 0:
                print(f"{i}/{len(pending)} robot shards packed | {len(rejects)} unreadable files", flush=True)
    (output / "rejected.json").write_text(json.dumps(rejects, indent=2) + "\n")
    if rejects:
        raise ValueError(f"{len(rejects)} motions could not be packed; see {output / 'rejected.json'}")
    totals = {s.id: {key: sum(rows[s.id][key] for rows in shards.values())
                     for key in ("files", "clips", "frames", "lie_resets")} for s in specs}
    if any(not rows[s.id]["clips"] for rows in shards.values() for s in specs):
        raise ValueError("Every training shard needs at least one clip for every robot; reduce --shards")
    index = dict(format="seed_packed_v1", dataset="seed", control_hz=50, split="train",
                 source_variants=len(keys), robots=totals, shards=shards)
    (output / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    print(json.dumps(totals, indent=2), flush=True)
    print(f"Wrote {output / 'index.json'}", flush=True)


if __name__ == "__main__":
    main()
