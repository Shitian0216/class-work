"""Evaluate EMA checkpoints on complete SEED motions and log to TensorBoard."""
import argparse
from collections import defaultdict
import hashlib
from itertools import accumulate
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .config import project_path
from .evaluate import evaluate_closed_loop
from .inference import evaluation_split, models_from_checkpoint
from .robot import SlotMap
from .seed import SeedLibrary, SeedShards, load_seed
from .task import RobotMDP


METRICS = ("survival_pct", "mean_return")


def clean_summary(report):
    rows = list(report["robots"].values())
    return dict(worst_robot_mean_return=min(row["mean_return"] for row in rows),
                worst_robot_survival_pct=min(row["survival_pct"] for row in rows),
                robot_mean_return=sum(row["mean_return"] for row in rows)/len(rows),
                robot_mean_survival_pct=sum(row["survival_pct"] for row in rows)/len(rows))


def save_best_clean(state, report, output_dir, suffix):
    """Select a shared checkpoint by the weakest robot, on one fixed clean benchmark."""
    if any(report.get(key, False) for key in ("observation_noise", "action_noise", "physical_randomization")):
        raise ValueError("Best-clean selection requires observation/action noise and physical randomization disabled")
    target = output_dir.parent / f"best_clean{suffix}.pt"
    metadata = target.with_suffix(".json")
    summary = clean_summary(report)
    keys = ("worst_robot_mean_return", "worst_robot_survival_pct", "robot_mean_return")
    if metadata.exists():
        previous = json.loads(metadata.read_text())
        if previous["benchmark_sha256"] != report["benchmark_sha256"]:
            raise ValueError("Cannot compare best checkpoints from different benchmarks")
        if ({name: row["clips"] for name, row in previous["robots"].items()} !=
                {name: row["clips"] for name, row in report["robots"].items()}):
            raise ValueError("Cannot compare best checkpoints with different robots or clip counts")
        if tuple(summary[key] for key in keys) <= tuple(previous["summary"][key] for key in keys):
            return False
    tmp = target.with_suffix(".partial")
    # Save the loaded snapshot: checkpoint.pt may be replaced while evaluation runs.
    torch.save(state, tmp)
    tmp.replace(target)
    record = {key: report[key] for key in ("checkpoint_iteration", "benchmark_sha256", "split")}
    record.update(summary=summary, selection_priority=keys, checkpoint=str(target),
                  observation_noise=False, action_noise=False,
                  robots={name: {key: row[key] for key in ("clips", *METRICS)}
                          for name, row in report["robots"].items()})
    tmp = metadata.with_suffix(".partial")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(metadata)
    print(f"Best clean shared checkpoint: {target} | weakest robot return "
          f"{summary['worst_robot_mean_return']:.4f}", flush=True)
    return True


def score_corpus(spec, shards, cache_dtype, score, batch_clips, device):
    totals = dict.fromkeys(METRICS, 0.)
    breakdown = defaultdict(float)
    clips = terminated = capped = 0
    for i, name in enumerate(shards.names):
        entries, values = shards.read(i, spec)
        if device.type == "cuda":
            # Keep similar reference lengths in a Warp batch to limit idle worlds.
            lengths = [row["length_50hz"] for row in entries]
            offsets = list(accumulate(lengths, initial=0))
            order = sorted(range(len(entries)), key=lengths.__getitem__, reverse=True)
            entries = [entries[index] for index in order]
            values = np.concatenate([values[offsets[index]:offsets[index + 1]] for index in order])
        offset = 0
        for start in range(0, len(entries), batch_clips):
            rows = entries[start:start + batch_clips]
            end = offset + sum(row["length_50hz"] for row in rows)
            lib = SeedLibrary(spec, rows, device, cache_dtype, packed=values[offset:end])
            offset = end
            result = score(lib)
            n = result["clips"]
            clips += n
            terminated += result["physically_terminated"]
            capped += result["capped"]
            for key in METRICS:
                totals[key] += n * result[key]
            for key, value in result["return_breakdown"].items():
                breakdown[key] += n * value
        if offset != len(values):
            raise ValueError(f"{name}: {spec.id} states and metadata disagree")
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(shards.names):
            print(f"{spec.id} evaluated {clips:,} clips across {i + 1}/{len(shards.names)} corpus shards", flush=True)
    return dict(clips=clips, completed=clips-terminated-capped, physically_terminated=terminated, capped=capped,
                return_breakdown={key: total / clips for key, total in breakdown.items()},
                **{key: total / clips for key, total in totals.items()})


@torch.inference_mode()
def full_motion_report(state, split=None, *, packed=False, batch_clips=32, device="cpu"):
    device = torch.device(device)
    cfg = state["config"]
    split = evaluation_split(cfg, split)
    data = cfg["dataset"]
    if packed and not data.get("packed_index"):
        raise ValueError("--packed-corpus requires a checkpoint trained with a packed SEED index")
    _, specs, maps, morphs, policy, _ = models_from_checkpoint(state, include_world=False, eval_device=device)
    if device.type == "cuda":
        maps = [SlotMap(spec, slots.names, device, sensor_only=slots.sensor_only)
                for spec, slots in zip(specs, maps, strict=True)]
        morphs = [morph.to(device) for morph in morphs]
        policy.to(device)
    benchmark = project_path(data["manifest"])
    shards = SeedShards(project_path(data["packed_index"]), [s.id for s in specs]) if packed else None
    robots = {}
    for robot, (spec, slots, morph) in enumerate(zip(specs, maps, morphs, strict=True)):
        def actor(history, goal):
            n = len(history)
            return slots.unpack(policy(slots.observation(history), slots.actor_goal(goal),
                                       morph.expand(n, -1), slots.mask.expand(n, -1), robot))

        def score(lib):
            mdp = RobotMDP.from_training(spec, lib, device, cfg["training"])
            return evaluate_closed_loop(spec, lib, mdp, cfg, actor, full_motion=True)

        if shards is None:
            robots[spec.id] = score(load_seed(benchmark, spec, device=device, split=split,
                                            cache_dtype=data["cache_dtype"]))
        else:
            robots[spec.id] = score_corpus(spec, shards, data["cache_dtype"], score, batch_clips, device)
    used_for_training = bool(data.get("packed_index")) or split != "validation"
    benchmark_hash = state["manifest_sha256"] if packed else hashlib.sha256(benchmark.read_bytes()).hexdigest()
    simulator = "MuJoCo Warp" if device.type == "cuda" else "MuJoCo CPU"
    return dict(checkpoint_iteration=state["iteration"], simulator=simulator, actor="EMA",
                observation_noise=False, action_noise=False, physical_randomization=False,
                start="first_reference_frame", full_motion=True,
                split="packed_corpus" if packed else split, includes_training_clips=used_for_training,
                benchmark_sha256=benchmark_hash, robots=robots)


def evaluate_checkpoint(path, output_dir, writer, split=None, *, packed=False, batch_clips=32, device="cpu",
                        select_best_clean=False):
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    iteration = state["iteration"]
    split = evaluation_split(state["config"], split)
    suffix = "" if split == "validation" and not state["config"]["dataset"].get("packed_index") else f"_{split}"
    if packed:
        suffix = "_packed_corpus"
    if torch.device(device).type == "cuda":
        suffix += "_mjwarp"
    output = output_dir / f"iter_{iteration:06d}{suffix}.json"
    finished = iteration >= state["config"]["training"]["iterations"]
    if not state["joint_updates"]:
        print(f"Checkpoint {iteration} contains world-model warmup only. Waiting for a trained EMA Actor.", flush=True)
        return finished
    cached = output.is_file()
    if packed and not cached:
        print(f"Checkpoint {iteration} | EMA Actor | full packed SEED | {device} | batch {batch_clips}", flush=True)
    report = (json.loads(output.read_text()) if cached else
              full_motion_report(state, split, packed=packed, batch_clips=batch_clips, device=device))
    for name, row in report["robots"].items():
        for key in METRICS:
            writer.add_scalar(f"eval/full_motion{suffix}/{name}/{key}", row[key], iteration)
        for key, value in row["return_breakdown"].items():
            writer.add_scalar(f"eval/full_motion{suffix}/{name}/return_breakdown/{key}", value, iteration)
    for key, value in clean_summary(report).items():
        writer.add_scalar(f"eval/full_motion{suffix}/summary/{key}", value, iteration)
    writer.flush()
    if select_best_clean:
        save_best_clean(state, report, output_dir, suffix)
    if not cached:
        with tempfile.NamedTemporaryFile(mode="w", dir=output_dir, suffix=".partial", delete=False) as temp:
            json.dump(report, temp, indent=2, allow_nan=False)
        Path(temp.name).replace(output)
        print(f"Saved {output}", flush=True)
    else:
        print(f"Checkpoint {iteration} already evaluated at {output}", flush=True)
    print(f"Iter {iteration} | {report['split']} | full-motion tracking", flush=True)
    print(f"{'Robot':<12} {'Clips':>8} {'Survival (%)':>14} {'Mean return':>13}", flush=True)
    for name, row in report["robots"].items():
        print(f"{name:<12} {row['clips']:>8} {row['survival_pct']:>14.3f} {row['mean_return']:>13.4f}", flush=True)
    return finished


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory containing checkpoint.pt")
    parser.add_argument("--watch", action="store_true", help="Evaluate new checkpoints as training saves them")
    parser.add_argument("--interval", type=float, default=30, help="Seconds between checkpoint checks")
    parser.add_argument("--split", choices=("train", "validation", "all"),
                        help="Rows from the fixed benchmark manifest (all for packed training by default)")
    parser.add_argument("--packed-corpus", action="store_true", help="Score all packed training clips in batches")
    parser.add_argument("--save-best-clean", action="store_true",
                        help="Save the shared checkpoint with the highest weakest-robot clean mean return")
    parser.add_argument("--batch-clips", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu",
                        help="Use MuJoCo on CPU or MJWarp on the first visible CUDA device")
    args = parser.parse_args()
    if args.interval <= 0 or args.batch_clips < 1:
        parser.error("--interval and --batch-clips must be positive")
    if args.packed_corpus and (args.watch or args.split):
        parser.error("--packed-corpus evaluates one checkpoint; omit --watch and --split")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda needs a visible NVIDIA GPU")
    device = "cuda:0" if args.device == "cuda" else "cpu"
    if not args.run.is_dir():
        parser.error(f"Run directory does not exist: {args.run}")
    checkpoint = args.run / "checkpoint.pt"
    if not args.watch and not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    output = args.run / "eval_full_motion"
    output.mkdir(exist_ok=True)
    seen = {}
    archive = args.run / "checkpoints"
    archived = set()
    if args.watch:
        print(f"Watching {checkpoint} for new saved models", flush=True)
    with SummaryWriter(log_dir=str(args.run / "tensorboard")) as writer:
        while True:
            if args.watch:
                for saved in sorted(archive.glob("iter_*.pt")):
                    stat = saved.stat()
                    version = stat.st_ino, stat.st_mtime_ns
                    if version not in seen:
                        seen[version] = evaluate_checkpoint(saved, output, writer, args.split, device=device,
                                                           select_best_clean=args.save_best_clean)
                    archived.add(saved)
            try:
                stat = checkpoint.stat()
            except FileNotFoundError:
                if not args.watch:
                    raise
            else:
                version = stat.st_ino, stat.st_mtime_ns
                if version not in seen:
                    seen[version] = evaluate_checkpoint(checkpoint, output, writer, args.split,
                                                        packed=args.packed_corpus, batch_clips=args.batch_clips,
                                                        device=device, select_best_clean=args.save_best_clean)
                if seen[version]:
                    if args.watch and any(saved not in archived for saved in archive.glob("iter_*.pt")):
                        continue
                    return
            if not args.watch:
                return
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
