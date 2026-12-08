"""Build the first three-robot experiment's aligned SEED manifest."""
import argparse
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from .geometry import quat_to_mat

from . import ROOT
from .config import load_config, project_path
from .robot import load_robot
from .seed import grounded_pose, read_reference


def candidates(source):
    # Keep flat ground actions without props, and actual ground-to-stand clips.
    for category, paths, regex in (
        ("getup", ("crawl/231010", "crawl/231024"), r"^stand_up_lying(?:_stomach|_side)?_"),
        ("locomotion", ("main/230906", "main/231120", "main/221012"), r"^walk_ff_loop_[\d]+_[LR]_(?:slow_|fast_)?\d+__"),
        ("gesture", ("main/210531", "main/211117", "main/230906"), r"^(looking_in_the_mirror|wave_|point_)"),
    ):
        for directory in paths:
            for p in sorted((source / directory).glob("*.npz")):
                if not p.stem.endswith("_M") and re.search(regex, p.stem):
                    yield category, p.relative_to(source)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="stage1/config.yaml")
    ap.add_argument("--output", default="data/seed/manifest.yaml")
    ap.add_argument("--train-per-stage", type=int, default=8)
    ap.add_argument("--val-per-stage", type=int, default=3)
    ap.add_argument("--train-getup", type=int, default=4)
    args = ap.parse_args()
    cfg = load_config(args.config)
    specs = [load_robot(r, cfg["sim"]) for r in cfg["robots"]]
    sources = {s.id: project_path(s.reference["source_dir"]) for s in specs}
    result, counts = [], Counter()
    targets = {k: args.train_per_stage + args.val_per_stage for k in ("locomotion", "gesture")}
    targets["getup"] = args.train_getup + args.val_per_stage
    # Fixed shuffled order picks diverse takes while splitting by complete source identity.
    rng = np.random.default_rng(80311)
    clips = list(candidates(project_path("../T800")))
    for idx in rng.permutation(len(clips)):
        category, relative = clips[idx]
        if counts[category] >= targets[category]:
            continue
        paths = [sources[s.id] / relative.with_suffix(".csv" if s.id == "g1" else ".npz") for s in specs]
        if not all(p.is_file() for p in paths):
            continue
        rows, states = [], []
        for s, p in zip(specs, paths, strict=True):
            row = dict(robot_id=s.id, source_clip_id=relative.with_suffix("").as_posix(),
                       source_variant="original", file=os.path.relpath(p, ROOT), source_fps=50,
                       source_t0=0.0, source_quat_order="euler_xyz_deg" if s.id == "g1" else s.reference["root_quat_order"],
                       format=s.reference["format"])
            rows.append(row)
            states.append(read_reference(p, s, row))
        n = min(map(len, states))
        if n < 60 or max(map(len, states)) - n > 1:
            continue  # no invented time alignment
        if category == "getup":
            up = np.stack([quat_to_mat(torch.from_numpy(s[:n, 3:7]))[:, 2, 2].numpy() for s in states])
            rising_from = np.flatnonzero((up[:, :n - 48] < 0.45).all(axis=0))
            if not len(rising_from):
                continue
            # Share one actual source frame across every embodiment's reset.
            ground = next((int(f) for f in rising_from[::4]
                           if all(grounded_pose(s, x[f]) is not None for s, x in zip(specs, states))), None)
            if ground is None:
                continue
            upright = np.flatnonzero((up[:, ground + 10:] > 0.82).all(axis=0))
            if not len(upright):
                continue
            upright = ground + 10 + int(upright[0])
            rise = min(ground + 10, upright - 1)
            spans = [("ground", 0, rise), ("rise", rise, upright), ("upright", upright, n)]
            for row in rows:
                row["lie_frames"] = [ground]
        else:
            spans = [(category, 0, n)]
        split = "validation" if counts[category] < args.val_per_stage else "train"
        counts[category] += 1
        for row in rows:
            result.append(dict(row, split=split, length_50hz=n,
                               phases=[dict(stage=name, start=a, end=b) for name, a, b in spans]))
    if any(counts[k] < n for k, n in targets.items()):
        raise RuntimeError(f"Only {dict(counts)} matched valid clips; need {targets}")
    out = Path(args.output)
    out.parent.mkdir(exist_ok=True, parents=True)
    result.sort(key=lambda e: (e["split"], e["source_clip_id"], e["robot_id"]))
    out.write_text(yaml.safe_dump(dict(dataset="seed", control_hz=50, clips=result), sort_keys=False))
    print(f"{out}: {dict(counts)} source clips, {len(result)} entries")


if __name__ == "__main__":
    main()
