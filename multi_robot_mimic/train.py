"""Train one shared world model, policy and value on SEED."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.checkpoint import checkpoint

from .torch_backends import configure_torch_backends
from .imagination_objective import actor_objective
from .party_optim import FlatAdam, MuonAdam as PartyMuonAdam
from .distributed_ops import (
    average_gradients, average_metrics, broadcast_module_state, broadcast_object, rank, world_size,
)
from .training_kernels import _frozen_parameters, make_adam
from . import network_base as uni
from .geometry import unflatten_state
from .optim import MuonAdam

from .config import load_config, normalize_training, project_path, validate
from .collection import ActionExploration, collection_settings, include_additive_observation_variance
from .discriminator import ExpertPairs, condition, discriminator_loss
from .distributed import merge_moments, training_device
from .getup import GetupResetSampler
from .guards import LossGuard
from .hybrid_sampling import HybridResetSampler
from .hybrid_score import MotionTrackingScore
from .instability import recovery_forecast_loss, recovery_window
from .networks import Discriminator, Policy, Value, WorldModel
from .party_learning import gradient_consistency, imitation_weight, make_mirror, mirror_windows, value_gradient_target
from .party_mdp import PartyTrainingMDP
from .party_sampling import PartyMotionSampler
from .replay import Replay
from .returns import actor_return, discounted_cap, lambda_returns, party_value_targets
from .robot import SlotMap, load_robot, morphology, semantic_union
from .rollout_metrics import RolloutReturns, summarize_returns
from .sampling import FAIL_RESET_SHARE, MotionResetSampler, UniResetSampler
from .robust_tracking import EpisodeStubbornResetSampler, StubbornResetSampler, StubbornScore
from .seed import SeedShards, load_seed
from .sim import RobotEnv
from .task import KEYPOINT_OBS_DIM, RobotMDP, observation_dim, orient_actor_goal, style_features
from .tensorboard_log import log_scalars


def sizes(total, count):
    return [total // count + (i < total % count) for i in range(count)]


def value_minibatches(horizon, robot_sizes, count, device):
    """Shuffle each robot's rollout samples, then draw from every robot per step."""
    width, offset = sum(robot_sizes), 0
    parts = []
    for n in robot_sizes:
        perm = torch.randperm(horizon * n, device=device)
        if perm.numel() < count:
            perm = perm.repeat(math.ceil(count / perm.numel()))[:count]
        flat = (perm // n) * width + perm % n + offset
        parts.append(torch.tensor_split(flat, count))
        offset += n
    return zip(*parts, strict=True)


def cat_states(states, dim=0):
    return tuple(torch.cat(x, dim) for x in zip(*states, strict=True))


def stack_states(states, dim=0):
    return tuple(torch.stack(x, dim) for x in zip(*states, strict=True))


def take(state, index):
    return tuple(x[index] for x in state)


def generalized_dynamics_error(predicted, reference, joint_mask):
    # Generalized-coordinate loss. Rotation matrices count as nine channels;
    # the factor 1/2 makes their squared error local-radian squared.
    position, rotation, _, _, joints, joint_velocity = predicted
    ref_position, ref_rotation, _, _, ref_joints, ref_joint_velocity = reference
    root_error = ((position - ref_position) / 0.01).square().sum(-1)
    root_error += 0.5 * ((rotation - ref_rotation) / 0.02).square().sum(dim=(-2, -1))
    joint_error = ((joints - ref_joints) / 0.1).square()
    joint_error += ((joint_velocity - ref_joint_velocity) / 3.14).square()
    root_and_joint_channels = 12 + 2 * joint_mask.sum(-1, keepdim=True)
    return (root_error + (joint_error * joint_mask[:, None]).sum(-1)) / root_and_joint_channels


class Timings:
    def __init__(self, device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.pending = defaultdict(list)
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.allocated_mib = defaultdict(float)
        self.reserved_mib = defaultdict(float)

    @contextmanager
    def stage(self, name):
        if self.cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
            before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            before.record()
            yield
            after.record()
            self.pending[name].append((before, after))
            self.allocated_mib[name] = max(self.allocated_mib[name], torch.cuda.max_memory_allocated(self.device)/2**20)
            self.reserved_mib[name] = max(self.reserved_mib[name], torch.cuda.max_memory_reserved(self.device)/2**20)
        else:
            before = time.perf_counter()
            yield
            self.seconds[name] += time.perf_counter() - before
        self.calls[name] += 1

    def report(self):
        if self.cuda:
            torch.cuda.synchronize()
            for key, events in self.pending.items():
                self.seconds[key] += sum(a.elapsed_time(b) for a, b in events) / 1000
            self.pending.clear()
        return {key: dict(total_seconds=v, mean_ms=1000*v/self.calls[key], calls=self.calls[key])
                | (dict(peak_torch_allocated_mib=self.allocated_mib[key],
                        peak_torch_reserved_mib=self.reserved_mib[key]) if self.cuda else {})
                for key, v in self.seconds.items()}


@dataclass
class Body:
    spec: object
    slots: SlotMap
    morph: torch.Tensor
    motion: object
    mdp: RobotMDP
    env: RobotEnv
    replay: Replay | None
    history: torch.Tensor
    rollout_returns: RolloutReturns
    mirror: object | None = None
    exploration: ActionExploration | None = None
    last_reward: torch.Tensor | None = None
    terminated: torch.Tensor | None = None
    truncated: torch.Tensor | None = None

    def goals(self, frames, count):
        native = self.mdp.goal(frames.flatten(), count)
        native = native.reshape(*frames.shape, count, self.mdp.goal_frame_dim)
        return self.slots.goal(native)

    def observation(self, s, a, xi, f, *, noisy=False):
        obs = self.mdp.obs(s, a, xi, f)
        return self.slots.observation(self.mdp.add_noise(obs) if noisy else obs)


@dataclass
class GradientFitBatch:
    robot: int
    body: Body
    state: tuple
    frames: torch.Tensor
    goal: torch.Tensor
    context: torch.Tensor
    target: tuple
    valid: torch.Tensor
    scale: torch.Tensor


class Learner:
    def __init__(self, cfg, device, output, writer=None, start_iteration=0):
        cfg = dict(cfg, training=normalize_training(cfg["training"]))
        self.rank, self.workers = rank(), world_size()
        validate(cfg, self.workers)
        self.cfg, self.device, self.output = cfg, torch.device(device), Path(output)
        self.writer = writer
        self.grad_buckets = {}
        self.t, self.w = (cfg[k] for k in ("training", "world_model"))
        self.uni_aligned = self.t.get("uni_aligned", False)
        self.full_motion = self.t.get("recipe") == "full_motion"
        self.sensor_only = self.t.get("sensor_only", False)
        self.stubborn = cfg.get("stubborn")
        self.getup = cfg.get("getup")
        ppo_settings = self.stubborn.get("ppo") if self.stubborn else None
        robot_ids = [robot["id"] for robot in cfg["robots"]]
        active_ids = ppo_settings.get("robot_ids", robot_ids) if ppo_settings else robot_ids
        if self.getup:
            active_ids = ["roban"]
        self.active_robot_indices = [i for i, rid in enumerate(robot_ids) if rid in active_ids]
        unstable_fraction = self.stubborn.get("replay_unstable_fraction", 0.0) if self.stubborn else 0.0
        score = StubbornScore if self.stubborn else MotionTrackingScore
        self.base_lr = self.w["lr"] * (math.sqrt(self.workers) if self.full_motion else 1.0)
        self.tracking_value_max = (score.max_step_reward / (1.0 - self.t["gamma"])
                              if self.full_motion and not self.getup else None)
        self.party = cfg.get("partymimic")
        self.d = cfg.get("discriminator", {"enabled": False})
        noise_profile = self.t.get("observation_noise_profile", "uni")
        self.noisy_observation_normalization = self.t.get("observation_normalization", "clean") == "noisy"
        self.noisy_imagination = self.t["observation_noise"] and noise_profile in (
            "geometric_noise", "sensor_noise", "uni_official", "partymimic", "proprioceptive")
        self.sim = cfg["sim"]
        self.payload_max = self.sim.get("wrist_payload", 0.0)
        self.lr_decay_start = None
        self.actor_skips = 0
        self.hist, self.ng, self.horizon = (self.t[k] for k in ("history_frames", "goal_frames", "imagination_steps"))
        torch.manual_seed(self.t["seed"] + self.rank)
        hybrid_precision = self.t.get("precision") == "mixed_bf16"
        cuda = self.device.type == "cuda"
        mixed_precision = self.w["amp"] == "bf16" and cuda
        self.hybrid_bf16 = hybrid_precision and mixed_precision
        if hybrid_precision and cuda:
            configure_torch_backends()
        else:
            torch.set_float32_matmul_precision("high" if cuda else "highest")
        uni.AMP_DTYPE = torch.bfloat16 if mixed_precision and not hybrid_precision else None
        self.manifest = project_path(cfg["dataset"]["manifest"])
        data = cfg["dataset"]
        self.partymimic_sampling = data.get("partymimic_sampling", False)
        self.reset_sampling = data.get("reset_sampling")
        self.hybrid_sampling = self.reset_sampling == "hybrid_return"
        self.cover_sampling = bool(self.party) or self.reset_sampling == "partymimic_cover"
        self.sampler_stats = {}
        index = project_path(data["packed_index"]) if data.get("packed_index") else None
        shards_per_batch = data.get("shards_per_batch", 1)
        self.shards = SeedShards(index, active_ids,
                                shared_lie_resets=data.get("shared_lie_resets", False),
                                shards_per_batch=shards_per_batch,
                                host_packed=data.get("host_packed", False),
                                lazy_fk=data.get("lazy_fk", False)) if index else None
        if (self.stubborn or self.getup) and len(self.shards.batches) != 1:
            raise ValueError("Recovery fine-tuning requires a single bank of all SEED motions")
        self.rotation_interval = data.get("shard_iterations", 1)
        self.shard = self.shard_at(start_iteration)
        self.manifest_hash = hashlib.sha256((index or self.manifest).read_bytes()).hexdigest()
        self.root_tracking = self.t.get("root_tracking", False)
        self.v_clip = self.t.get("v_clip", 0.0)
        self.v_clip_raw = self.t.get("v_clip_raw", False)
        self.bound_value = self.t.get("bound_value", False) and not self.v_clip
        self.w_guard = LossGuard(self.t["wm_guard"]) if self.t.get("wm_guard") else None
        self.v_guard = LossGuard(self.t["v_guard"]) if self.t.get("v_guard") else None
        self.v_saturation = torch.zeros((), device=device)
        self.clip_end_terminal = self.t.get("clip_end_terminal", False)
        self.robot_norm = self.t.get("robot_specific_normalization", False)
        self.bodies = []
        specs = [load_robot(robot, self.sim) for robot in cfg["robots"]]
        self.slots = semantic_union(specs)
        self.j = len(self.slots)
        self.obs_err = KEYPOINT_OBS_DIM if self.t.get("obs_err") == "kp" else 0
        self.obs_dim = observation_dim(self.j, self.root_tracking, bool(self.obs_err), self.uni_aligned,
                                       self.sensor_only)
        self.critic_body_dim = 3*max(len(spec.tracked) for spec in specs) if self.party else 0
        extra_dim = self.j + self.critic_body_dim + self.j + 4 + 2*(self.payload_max > 0) if self.party else 0
        if self.uni_aligned:
            extra_dim = self.j + 4 + 2*(self.payload_max > 0)
        clip_start_partition = (self.rank, self.workers) if shards_per_batch > 1 else None
        for index in self.active_robot_indices:
            spec, rcfg = specs[index], cfg["robots"][index]
            n = self.local_batch(rcfg["num_envs"])
            sm = SlotMap(spec, self.slots, device, sensor_only=self.sensor_only)
            mb = morphology(spec, self.slots, sm)
            motion = self.motion_for(spec)
            if self.party:
                mdp = PartyTrainingMDP(spec, motion, device, self.party, wrist_payload=self.payload_max)
            elif self.stubborn:
                mdp = StubbornScore.from_training(spec, motion, device, self.t, stubborn=self.stubborn)
            elif self.full_motion:
                mdp = MotionTrackingScore.from_training(spec, motion, device, self.t)
            else:
                mdp = RobotMDP.from_training(spec, motion, device, self.t)
            paper_dynamics = self.stubborn.get("paper_dynamics") if self.stubborn else None
            getup_push = self.stubborn.get("getup_push") if self.stubborn else None
            env = RobotEnv(spec, mdp, n, self.sim, device, clip_start_partition=clip_start_partition,
                           reset_sampler=self.sampler_for(spec, mdp, n), paper_dynamics=paper_dynamics,
                           getup_push=getup_push, getup=self.getup, iteration=start_iteration)
            replay = None if ppo_settings else Replay(
                cfg["replay"]["steps_per_env"], n, device, spec.J, env.xi.shape[-1],
                unstable_fraction=unstable_fraction, getup=bool(self.getup))
            exploration = None
            if self.t["action_noise"] > 0.0:
                exploration = ActionExploration(
                    n, device, self.t["action_noise"], self.t.get("collect_det_frac", 0.0),
                    self.t.get("clean_action_record", False))
            body = Body(spec, sm, mb, motion, mdp, env, replay,
                        torch.zeros(n, self.hist, self.obs_dim, device=device),
                        RolloutReturns(n, motion.clip_end[motion.clip_id], self.sim["max_episode_steps"],
                                       mdp.max_step_reward, uni_episode_return=self.uni_aligned,
                                       hold_reference=bool(self.stubborn), separate_immune=bool(self.getup)),
                        mirror=make_mirror(spec, device, self.payload_max) if self.w.get("wm_mirror") else None,
                        exploration=exploration,
                        terminated=torch.zeros((), device=device, dtype=torch.long),
                        truncated=torch.zeros((), device=device, dtype=torch.long))
            self.bodies.append(body)
        print(f"Rank {self.rank}/{self.workers} robots:",
              [(b.spec.id, b.spec.J, b.env.n, b.motion.num_frames) for b in self.bodies],
              f"| {self.j} semantic slots | {self.sim['backend']} on {self.device}", flush=True)
        self.world = WorldModel(self.w, self.j, len(specs), self.sim["ctrl_dt"], self.t["morphology_dim"],
                                robot_norm=self.robot_norm, payload=self.payload_max > 0,
                                bf16_forward=self.hybrid_bf16, learn_termination=bool(self.getup)).to(device)
        self.policy = Policy(self.t, self.j, self.sim["action_clip"], len(specs)).to(device)
        if self.policy.ref_skip:
            for i, body in zip(self.active_robot_indices, self.bodies, strict=True):
                self.policy.set_reference_control(i, body.spec, body.slots)
        self.value = Value(self.t, self.j, len(specs), extra_dim=extra_dim, immune_input=bool(self.getup)).to(device)
        self.disc = None
        if self.d.get("enabled", True):
            self.disc = Discriminator(self.d, self.t["morphology_dim"], self.w["no_sync"]).to(device)
        for module in (self.world, self.policy, self.value):
            broadcast_module_state(module)
        if self.disc is not None:
            broadcast_module_state(self.disc)
        self.ema = AveragedModel(self.policy, multi_avg_fn=get_ema_multi_avg_fn(self.t["policy_ema"]),
                                use_buffers=bool(self.party) or self.uni_aligned).requires_grad_(False)
        if self.party:
            cuda = self.device.type == "cuda"
            lr = self.w["lr"]
            kwargs = dict(lr=lr, weight_decay=self.party["muon_wd"], fused=cuda, capturable=cuda)
            self.opt_w = PartyMuonAdam(self.world, [self.world.net], betas=(0.9, 0.999), flat_adam=True, **kwargs)
            self.opt_p = PartyMuonAdam(self.policy, [self.policy.enc, self.policy.dec],
                                       io=self.party["pi_muon_io"], **kwargs)
            self.opt_v = FlatAdam(self.value.parameters(), lr)
        elif self.getup:
            self.opt_w = self.optimizer(self.world, [self.world.net], "adam")
            self.opt_p = self.optimizer(self.policy, [self.policy.enc, self.policy.dec], "adam", betas=(0.9, 0.95))
            self.opt_v = self.optimizer(self.value, [self.value.net], "adam")
        else:
            wm_betas = {"betas": (0.9, 0.999)} if self.uni_aligned or self.full_motion else {}
            self.opt_w = self.optimizer(self.world, [self.world.net], self.w["optimizer"], **wm_betas)
            self.opt_p = self.optimizer(self.policy, [self.policy.enc, self.policy.dec], self.t["policy_optimizer"])
            if self.full_motion:
                self.opt_v = self.optimizer(self.value, [self.value.net], "muon", betas=(0.9, 0.999))
            else:
                self.opt_v = self.optimizer(self.value, [self.value.net], "adam")
        self.opt_d = self.pairs = None
        if self.disc is not None:
            self.opt_d = make_adam(self.disc.parameters(), self.device.type, lr=self.d["lr"],
                                   weight_decay=self.d["weight_decay"])
            self.pairs = ExpertPairs(self.bodies, device)
        self.world_step = self.world.step
        self.decode = self.policy.decode
        if self.uni_aligned:
            # Uni only clips the commands sent to the physical simulator.
            self.decode = partial(self.decode, clip=False)
        if self.w["compile"] and self.device.type == "cuda" and not ppo_settings:
            self.world_step = torch.compile(self.world.step)
            self.decode = torch.compile(self.decode)
        self.compile_seconds = {}
        self.iteration = self.w_updates = self.joint_updates = self.value_updates = 0
        self.policy_resume_iteration = 0
        self.previous_sim_steps = [0] * len(specs)
        self.stubborn_previous_control_steps = 0
        self.step_accumulator = 0.0
        self.timer = Timings(self.device)
        self.value_mean = torch.zeros((), device=device)
        self.value_std = torch.ones((), device=device)
        self.start_clock = time.perf_counter()
        self.ppo = None
        if ppo_settings:
            from .robust_ppo import StubbornPPO
            self.ppo = StubbornPPO(self, ppo_settings)

    def shard_at(self, iteration):
        if self.shards is None:
            return None
        return iteration // self.rotation_interval % len(self.shards.batches)

    def motion_for(self, spec):
        data = self.cfg["dataset"]
        dtype = data["cache_dtype"]
        if self.shards is not None:
            return self.shards.load(self.shard, spec, self.device, dtype, host_cache_dtype=data.get("host_cache_dtype"))
        return load_seed(self.manifest, spec, self.device, cache_dtype=dtype)

    def sampler_for(self, spec, mdp, envs):
        if self.getup:
            return GetupResetSampler(mdp.motion, envs, self.sim["max_episode_steps"],
                                     gamma=self.t["gamma"], max_step_reward=mdp.max_step_reward)
        if self.stubborn:
            if self.stubborn.get("online_episode_updates"):
                return EpisodeStubbornResetSampler(mdp.motion, envs, self.stubborn, seed=self.t["seed"])
            return StubbornResetSampler(mdp.motion, envs, self.stubborn, workers=self.workers)
        if self.hybrid_sampling:
            return HybridResetSampler(mdp.motion, envs, self.sim["ctrl_dt"], mdp.max_step_reward,
                                      workers=self.workers)
        if self.uni_aligned:
            sampler = UniResetSampler(mdp.motion, envs, self.t["gamma"], mdp.max_step_reward)
            self.restore_sampler(sampler, spec.id)
            return sampler
        if not self.partymimic_sampling:
            return None
        params = (mdp.motion, envs, self.t["gamma"], mdp.max_step_reward,
                  self.sim.get("include_ground_references", False))
        fail_reset = self.cfg["dataset"].get("fail_reset", FAIL_RESET_SHARE)
        if self.cover_sampling:
            key = f"{self.manifest_hash}:{self.shards.batch_name(self.shard) if self.shards else 'all'}"
            sampler = PartyMotionSampler(spec, *params, self.party, key,
                                         alloc_last=self.reset_sampling != "partymimic_cover", fail_reset=fail_reset)
        else:
            sampler = MotionResetSampler(*params, fail_reset=fail_reset)
        self.restore_sampler(sampler, spec.id)
        return sampler

    def restore_sampler(self, sampler, robot):
        state = self.sampler_stats.get(self.shard, {}).get(robot)
        if isinstance(state, dict):
            sampler.stats.copy_(state["bins"])
            sampler.cover.load_state_dict(state["cover"])
        elif state is not None:
            sampler.stats.copy_(state)

    def save_sampler_stats(self):
        if not (self.partymimic_sampling or self.uni_aligned):
            return
        batch = {}
        for body in self.bodies:
            sampler = body.env.reset_sampler
            stats = sampler.stats
            if self.workers > 1:
                stats = stats.clone()
                dist.all_reduce(stats)
                stats.div_(self.workers)
            saved = stats.to("cpu", copy=True)
            if self.cover_sampling:
                saved = {"bins": saved, "cover": sampler.cover_state_dict()}
            batch[body.spec.id] = saved
        self.sampler_stats[self.shard] = batch

    def rotate_shard(self, iteration):
        shard = self.shard_at(iteration)
        if shard == self.shard:
            return
        self.save_sampler_stats()
        self.shard = shard
        for body in self.bodies:
            body.env.reset_sampler = None
            motion = self.motion_for(body.spec)
            body.motion = body.mdp.motion = body.env.motion = motion
            body.mdp.kin = motion.kin
            if self.party:
                body.mdp.set_motion(motion)
            body.replay.clear()
            body.rollout_returns.clip_end = motion.clip_end[motion.clip_id]
            body.rollout_returns.episode_reward.zero_()
            body.env.reset_sampler = self.sampler_for(body.spec, body.mdp, body.env.n)
            body.env.reset_for_training()
        if self.disc is not None:
            self.pairs = ExpertPairs(self.bodies, self.device)
        if self.rank == 0:
            print(f"SEED shard {self.shards.batch_name(shard)} at iteration {iteration + 1}", flush=True)
        self.collect(self.t["initial_collect_steps"])

    def local_batch(self, total):
        return sizes(total, self.workers)[self.rank]

    def optimizer(self, module, nets, name, **options):
        kw = dict(lr=self.base_lr, fused=self.device.type == "cuda", **options)
        if name == "muon":
            optimizer = MuonAdam(module, nets, **kw)
            if self.full_motion:
                # Keep stock Muon's decoupled weight decay.
                # Here .step() is eager, so the stock Muon reads the live LR.
                for group in optimizer.muon.param_groups:
                    group["weight_decay"] = 0.1
            return optimizer
        if name == "adam":
            return torch.optim.Adam(module.parameters(), **kw)
        raise ValueError(f"Unknown optimizer: {name}")

    def lr(self):
        if self.getup:
            return self.w["lr"]
        frac = min(1.0, self.iteration / self.t["lr_decay_iterations"])
        return self.base_lr * (0.03 + 0.97 * (1 + math.cos(math.pi*frac))/2)

    def finite(self, value, name):
        if self.w["no_sync"] and self.device.type == "cuda":
            torch._assert_async(torch.isfinite(value).all(), f"Non-finite {name}")
        elif not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite {name} at iteration {self.iteration + 1}")

    def fit_step(self, loss, module, optimizer, max_norm, guard, name, *, guard_loss=None):
        if guard is None:
            self.finite(loss, f"{name} loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(module.parameters(), bucket_cache=self.grad_buckets)
        grad_norm = nn.utils.clip_grad_norm_(module.parameters(), max_norm)
        if guard is None:
            self.finite(grad_norm, f"{name} gradient")
        elif not guard.accepts(loss if guard_loss is None else guard_loss, grad_norm):
            return False
        optimizer.step()
        return True

    def apply_collection_push(self, env):
        if self.stubborn:
            elapsed = self.stubborn_previous_control_steps + env.sim_steps // env.n
            duration = self.stubborn["push_ramp_steps"]
        else:
            elapsed = self.iteration - env.robustness["start_iteration"]
            duration = env.robustness["ramp_iterations"]
        ramp = min(1.0, max(0.0, elapsed / duration))
        return env.apply_training_push(0.4 + 0.6 * ramp)

    @torch.no_grad()
    def collect(self, steps):
        for _ in range(steps):
            for i, b in zip(self.active_robot_indices, self.bodies, strict=True):
                e, m = b.env, b.slots
                if e.robustness:
                    pushed = self.apply_collection_push(e)
                    if self.stubborn:
                        b.replay.mark_boundary_before(pushed)
                state = unflatten_state(e.state())
                obs = b.mdp.obs(state, e.a_prev, e.xi, e.f)
                goal = m.actor_goal(b.mdp.actor_goal(e.f, self.ng, state[1]))
                mask, mb = m.mask.expand(e.n, -1), b.morph.expand(e.n, -1)
                if not self.noisy_observation_normalization:
                    self.policy.observe(m.observation(obs), goal, mask, i)
                if self.t["observation_noise"]:
                    obs = b.mdp.add_noise(obs)
                if self.noisy_observation_normalization and not self.full_motion:
                    # Reuse the same noisy input seen by the policy.
                    self.policy.observe(m.observation(obs), goal, mask, i)
                obs = m.observation(obs).unsqueeze(1)
                new_hist = torch.cat((b.history[:, 1:], obs), 1)
                b.history = torch.where((e.ep_step == 0)[:, None, None], obs.expand_as(new_hist), new_hist)
                a = m.unpack(self.policy(b.history, goal, mb, mask, i))
                if b.exploration is None:
                    tr = e.step(a)
                else:
                    executed, recorded = b.exploration(a)
                    tr = e.step(executed, recorded_action=recorded)
                b.replay.add(tr)
                if self.noisy_observation_normalization and self.full_motion:
                    # Include this sensor sample after the action has been collected.
                    self.policy.observe(obs.squeeze(1), goal, mask, i)
                b.rollout_returns.add(tr)
                b.last_reward = tr["r"].mean()
                b.terminated.add_(tr["terminated"].sum())
                b.truncated.add_(tr["truncated"].sum())
                live = (~tr["invalid"])[:, None] if self.getup else None
                self.world.observe(i, m.state(unflatten_state(tr["s"])), m.pack(tr["a"]),
                                   m.state(unflatten_state(tr["s1"])), m.context(tr["xi"], self.payload_max),
                                   mb, mask, live=live)

    def update_w(self, *, report_recovery=False):
        # The tracking model predicts seven transitions from eight states.
        k = self.w["window"] - int(self.full_motion and not self.getup)
        ns = sizes(self.local_batch(self.w["batch_windows"]), len(self.bodies))
        states, targets, actions, contexts, masks, morphs, valid, ids = [], [], [], [], [], [], [], []
        over_threshold, unstable_starts, termination_rows = [], [], []
        forecast = self.w.get("recovery_forecast")
        recovery = []
        for i, b, n in zip(self.active_robot_indices, self.bodies, ns, strict=True):
            row = b.replay.sample_window(n, k, push_lookback=forecast["push_lookback"] if forecast else 0)
            if b.mirror is not None:
                mirror_windows(row, int(n*self.w["wm_mirror"]), b.mirror)
            sm = b.slots
            states.append(sm.state(unflatten_state(row["s"][:, 0])))
            targets.append(sm.state(unflatten_state(row["s1"])))
            if forecast:
                reference = b.motion.ref_state(row["f"][:, 0])
                recovery.append(recovery_window(states[-1], reference, row["after_push"]))
            if report_recovery:
                frames = row["f"][:, -1]
                next_frames = (frames + 1).minimum(b.motion.clip_end[b.motion.clip_id[frames]])
                over_threshold.append(b.mdp.bad_tracking(unflatten_state(row["s1"][:, -1]),
                                                         b.motion.ref_state(next_frames)))
                if "unstable" in row:
                    unstable_starts.append(row["unstable"][:, 0].float().mean())
            actions.append(sm.pack(row["a"]))
            contexts.append(sm.context(row["xi"], self.payload_max))
            masks.append(sm.mask.expand(n, -1))
            morphs.append(b.morph.expand(n, -1))
            valid.append(row["mask"])
            if self.getup and self.getup["immune_probability"] < 1.0:
                frames = (row["f"] + 1).minimum(b.motion.clip_end[b.motion.clip_id[row["f"]]])
                termination_rows.append((b.motion.ref_state(frames), row["terminated"], row["mask"] & ~row["immune"]))
            ids += [i]*n
        ids = torch.tensor(ids, device=self.device)
        s, s1 = cat_states(states), cat_states(targets)
        a, ctx, mask, mb = map(torch.cat, (actions, contexts, masks, morphs))
        mean, std, errstd = self.world.scales(ids)
        predictions = []
        for j in range(k):
            s = self.world_step(s, a[:, j], ctx[:, j], mb, mask, mean, std, ids)
            predictions.append(s)
        predicted = stack_states(predictions, dim=1)
        if self.full_motion:
            error = generalized_dynamics_error(predicted, s1, mask)
        else:
            err = (self.world.state_error(predicted, s1) / errstd[:, None]).square()
            root = err[..., :12].sum(-1)
            joint = (err[..., 12:] * mask[:, None].repeat(1, 1, 2)).sum(-1)
            joints = 2*mask.sum(-1, keepdim=True)
            if self.party or self.uni_aligned:
                error = (root + joint) / (12 + joints)
            else:
                error = self.w["root_weight"]*root/12 + self.w["joint_weight"]*joint/joints
        losses, final = [], []
        for er, ok in zip(error.split(ns), valid, strict=True):
            denom = len(er) if self.party or self.uni_aligned else ok.sum().clamp_min(1)
            losses.append(torch.where(ok, er, 0).sum() / denom)
            final.append(torch.where(ok[:, -1], er[:, -1], 0).sum() / ok[:, -1].sum().clamp_min(1))
        loss = torch.stack(losses).mean()
        term_loss = None
        if termination_rows:
            # The termination head shares the autoregressive dynamics predictions.
            term_losses = []
            for (position, rotation), (ref, terminated, live) in zip(
                    zip(*(x.split(ns) for x in predicted[:2]), strict=True), termination_rows, strict=True):
                logits = self.world.term_head((position, rotation), ref)
                bce = F.binary_cross_entropy_with_logits(logits, terminated.to(logits.dtype), reduction="none")
                term_losses.append(torch.where(live, bce, 0.).sum() / live.sum().clamp_min(1))
            term_loss = torch.stack(term_losses).mean()
            loss = loss + term_loss
        training_loss = loss
        forecast_metrics = {}
        if forecast:
            extra, forecast_metrics = recovery_forecast_loss(predicted, s1, torch.cat(valid),
                                                             torch.cat(recovery), forecast["horizons"])
            training_loss = loss + forecast["loss_weight"] * extra
        self.w_updates += self.fit_step(training_loss, self.world, self.opt_w, self.w["grad_clip_norm"],
                                        self.w_guard, "W", guard_loss=loss)
        reporting_scale = k if self.party or self.uni_aligned else 1
        metrics = {"wm_loss": loss.detach()/reporting_scale, "wm8": torch.stack(final).mean().detach()}
        metrics.update(forecast_metrics)
        if term_loss is not None:
            metrics["wm/termination_bce"] = term_loss.detach()
        if self.bound_value or self.v_clip or self.uni_aligned or self.full_motion:
            for body, avg, last in zip(self.bodies, losses, final, strict=True):
                metrics[f"wm/{body.spec.id}/loss"] = avg.detach()/reporting_scale
                metrics[f"wm/{body.spec.id}/step8"] = last.detach()
        if report_recovery:
            for body, err, valid_steps, bad in zip(self.bodies, error.detach().split(ns), valid,
                                                  over_threshold, strict=True):
                used = valid_steps[:, -1] & bad
                prefix = f"wm/{body.spec.id}"
                metrics[f"{prefix}/above_threshold_windows"] = used.sum()
                metrics[f"{prefix}/above_threshold_error_sum"] = torch.where(used, err[:, -1], 0).sum()
            if unstable_starts:
                for body, frequency in zip(self.bodies, unstable_starts, strict=True):
                    metrics[f"wm/{body.spec.id}/unstable_start_fraction"] = frequency
        return metrics

    def update_d(self):
        ns = sizes(self.local_batch(self.d["batch_pairs"]), len(self.bodies))
        loss, (bce, gp, pair) = discriminator_loss(
            self.disc, self.bodies, ns, self.pairs, self.d)
        self.finite(loss, "D loss")
        self.opt_d.zero_grad(set_to_none=True)
        loss.backward()
        average_gradients(self.disc.parameters(), bucket_cache=self.grad_buckets)
        self.opt_d.step()
        return dict(d_loss=loss.detach(), d_bce=bce.detach(), d_gp=gp.detach(), d_pair=pair.detach())

    def update_policy_value(self):
        h = self.horizon
        hold_reference = self.clip_end_terminal or self.full_motion
        if self.stubborn:
            active = [(i, b, None) for i, b in zip(self.active_robot_indices, self.bodies, strict=True)]
        else:
            eligible = [b.replay.eligible(b.motion.clip_end[b.motion.clip_id], 1 if hold_reference else h)
                        for b in self.bodies]
            ready = torch.stack([starts.any() for starts in eligible]).to(torch.int32)
            if self.workers > 1:
                # All ranks must use the same robot set and enter the same updates.
                dist.all_reduce(ready, op=dist.ReduceOp.MIN)
            active = [(i, b, starts) for i, b, starts, ok in
                      zip(self.active_robot_indices, self.bodies, eligible, ready.tolist(), strict=True) if ok]
        if (self.party or self.uni_aligned or self.full_motion) and len(active) != len(self.bodies):
            return {"imagination_robots": 0, "imagination_waiting_for_robots": len(self.bodies) - len(active)}
        if not active:
            return {"imagination_robots": 0}
        ns = sizes(self.local_batch(self.t["imagination_batch"]), len(active))
        batches, hist, contexts, previous, masks, morphs, ids, goal_list, remaining = [], [], [], [], [], [], [], [], []
        actor_references = []
        offset = 0
        for (i, b, eligible), n in zip(active, ns, strict=True):
            start_weight = b.env.reset_sampler.start_weight if self.party else None
            start, history = b.replay.sample_start(n, self.hist, eligible, start_weight)
            offsets = torch.arange(h + 1, device=self.device)[:, None]
            f = start["f"][None] + offsets
            if hold_reference:
                end = b.motion.clip_end[b.motion.clip_id[start["f"]]][None]
                if self.stubborn:
                    remaining.append((self.sim["max_episode_steps"] - start["ep_step"] - offsets).clamp_min(0))
                elif self.clip_end_terminal:
                    remaining.append((end - f).clamp_min(0))
                f = f.minimum(end)
            xi = start["xi"]
            g = b.goals(f, self.ng)
            if self.sensor_only:
                actor_references.append(b.slots.actor_goal(b.mdp.actor_reference(f[:-1], self.ng)))
            with torch.no_grad():
                o = b.observation(unflatten_state(history["s"]), history["a_prev"], history["xi"],
                                  history["f"], noisy=self.t["observation_noise"])
                if self.full_motion and self.t["observation_noise"]:
                    # The leading padding reuses the oldest real frame's sensor noise.
                    real_steps = torch.minimum(start["age"], start["ep_step"])
                    first_real = (self.hist - 1 - real_steps).clamp_min(0)
                    idx = torch.arange(self.hist, device=self.device).maximum(first_real[:, None])
                    o = o.gather(1, idx[..., None].expand_as(o))
                hist.append(o)
            batches.append((b, slice(offset, offset+n), start, f, xi))
            offset += n
            goal_list.append(g)
            contexts.append(b.slots.context(xi, self.payload_max))
            previous.append(b.slots.pack(start["a_prev"]))
            masks.append(b.slots.mask.expand(n, -1))
            morphs.append(b.morph.expand(n, -1))
            ids += [i]*n
        s = cat_states([b.slots.state(unflatten_state(st["s"])) for b, _, st, _, _ in batches])
        obs, ctx, prev, mask, mb = map(torch.cat, (hist, contexts, previous, masks, morphs))
        goals = torch.cat(goal_list, 1)
        if self.sensor_only:
            preview = torch.cat(actor_references, 1)
        ids = torch.tensor(ids, device=self.device)
        mean, std, _ = self.world.scales(ids)
        gamma = self.t["gamma"]
        time_left = torch.cat(remaining, 1) if remaining else None
        caps = None
        if self.bound_value:
            per_step = self.bodies[0].mdp.max_step_reward
            if self.disc is not None:
                per_step += self.sim["ctrl_dt"] * self.d["style_weight"] * self.disc.style_max
            caps = (discounted_cap(time_left, gamma, per_step) if time_left is not None else
                    per_step / (1 - gamma))
        large = self.device.type == "cuda" and len(mask) > 512
        states, commands = [s], [prev]
        auxiliary_metrics, gradient_batches = {}, []
        for b, _, start, _, _ in batches:
            if "unstable" in start:
                auxiliary_metrics[f"imag/{b.spec.id}/unstable_start_fraction"] = start["unstable"].float().mean()
        frozen = [self.world, self.value]
        if self.disc is not None:
            frozen.append(self.disc)
        with self.timer.stage("imagination"), _frozen_parameters(frozen):
            if not self.sensor_only:
                with torch.autocast("cuda", torch.bfloat16, enabled=self.hybrid_bf16):
                    z = self.policy.encode(goals[:-1], mask, ids)
            reference = self.policy.reference_action(goals[:-1], ids)
            for k in range(h):
                ref_action = None if reference is None else reference[k]
                if self.sensor_only:
                    with torch.autocast("cuda", torch.bfloat16, enabled=self.hybrid_bf16):
                        if large:
                            z_k = checkpoint(self.encode_actor_goal, preview[k], s[1], mask, ids,
                                             use_reentrant=False)
                        else:
                            z_k = self.encode_actor_goal(preview[k], s[1], mask, ids)
                else:
                    z_k = z[k]
                if large:
                    with torch.autocast("cuda", torch.bfloat16, enabled=self.hybrid_bf16):
                        a = checkpoint(self.decode, obs, z_k, mb, mask, ids, ref_action,
                                       use_reentrant=False).float()
                    s = checkpoint(self.world_step, s, a, ctx, mb, mask, mean, std, ids, use_reentrant=False)
                else:
                    with torch.autocast("cuda", torch.bfloat16, enabled=self.hybrid_bf16):
                        a = self.decode(obs, z_k, mb, mask, ids, ref_action).float()
                    s = self.world_step(s, a, ctx, mb, mask, mean, std, ids)
                states.append(s)
                commands.append(a)
                if k + 1 < h:
                    observations = []
                    for b, ix, _, f, xi in batches:
                        native = b.slots.native_state(take(s, ix))
                        native_a = b.slots.unpack(a[ix])
                        args = (native, native_a, xi, f[k+1])
                        if large and self.obs_err:
                            o = checkpoint(b.observation, *args, noisy=self.noisy_imagination, use_reentrant=False)
                        else:
                            o = b.observation(*args, noisy=self.noisy_imagination)
                        observations.append(o)
                    o = torch.cat(observations)
                    obs = torch.cat((obs[:, 1:], o.unsqueeze(1)), 1)
            all_s = stack_states(states)
            all_a = torch.stack(commands)
            rewards, style_rewards, dones, inputs, input_masks = [], [], [], [], []
            end_inputs, end_masks = [], []
            for b, ix, start, f, _ in batches:
                shared_s = take(all_s, (slice(None), ix))
                native = b.slots.native_state(shared_s)
                a = b.slots.unpack(all_a[:, ix])
                base, style, done = self.imagined_reward(b, native, a, f, large, immune=start.get("immune"))
                rewards.append(base)
                if style is not None:
                    style_rewards.append(style)
                dones.append(done)
                if self.party:
                    with torch.no_grad():
                        v_in, v_mask = self.value_features(b, shared_s, f, goals[:, ix], ctx[ix])
                    end_input, end_mask = self.value_features(b, take(shared_s, -1), f[-1], goals[-1, ix], ctx[ix])
                    end_inputs.append(end_input)
                    end_masks.append(end_mask)
                elif self.uni_aligned:
                    context = ctx[ix].expand(h+1, -1, -1)
                    context_mask = torch.ones_like(context)
                    context_mask[..., 1:1 + self.j] = mask[ix]
                    v_in, v_mask = self.value.features(
                        shared_s, None, goals[:, ix], mb[ix].expand(h+1, -1, -1),
                        mask[ix].expand(h+1, -1, -1), context, context_mask,
                    )
                else:
                    ref = b.motion.ref_state(f)
                    v_in, v_mask = self.value.features(shared_s, ref, goals[:, ix],
                                                       mb[ix].expand(h+1, -1, -1), mask[ix].expand(h+1, -1, -1))
                    if self.getup:
                        immune = start["immune"].view(1, -1, 1).expand(h+1, -1, -1)
                        v_in = torch.cat((v_in, immune.to(v_in.dtype)), -1)
                        v_mask = torch.cat((v_mask, torch.ones_like(immune, dtype=v_mask.dtype)), -1)
                        auxiliary_metrics[f"imag/{b.spec.id}/immune_fraction"] = immune.float().mean()
                inputs.append(v_in)
                input_masks.append(v_mask)
            base, done = torch.cat(rewards, 1), torch.cat(dones, 1)
            style = torch.cat(style_rewards, 1) if style_rewards else None
            r = base if style is None else base + style
            physical_done = done
            if time_left is not None:
                physical_done = torch.where(time_left[:-1] > 0, done, 0.)
                done = torch.where(time_left[1:] == 0, 1., done)
                r = torch.where(time_left[:-1] > 0, r, 0.)
            v_in, v_mask = torch.cat(inputs, 1), torch.cat(input_masks, 1)
            end_in = torch.cat(end_inputs) if self.party else v_in[-1]
            end_mask = torch.cat(end_masks) if self.party else v_mask[-1]
            end_value = self.value(end_in, end_mask, ids)
            if not self.full_motion:
                end_value = end_value * self.value_std + self.value_mean
            raw_end_value = end_value.detach()
            if self.tracking_value_max is not None:
                end_value = end_value.clamp_max(self.tracking_value_max)
            elif self.v_clip:
                end_value = end_value.clamp(-self.v_clip, self.v_clip)
            elif caps is not None:
                end_value = end_value.clamp_max(caps[-1] if torch.is_tensor(caps) else caps)
            bootstrap_clipped = (raw_end_value != end_value.detach()).float().mean()
            if time_left is not None:
                end_value = torch.where(time_left[-1] > 0, end_value, 0.)
            if self.party:
                objective, cont, _ = actor_objective(r, done, end_value, gamma, loop_cumprod=True)
            else:
                objective, _, cont = actor_return(r, done, end_value, gamma)
            pi_loss = -torch.stack([item.mean() for item in objective.split(ns)]).mean()
            if self.getup:
                pi_loss = pi_loss / h
            gc_on = self.party and self.party["v_gcons"] > 0
            if self.party and self.party["sil"] > 0:
                sil, fraction = self.self_imitation(batches, active, commands[1], ctx, v_in[0], v_mask[0])
                pi_loss = pi_loss + self.party["sil"] * sil
                auxiliary_metrics.update(sil_loss=sil.detach(), sil_positive_fraction=fraction)
            if gc_on:
                for step in states[1:-1]:
                    for component in step:
                        if component.requires_grad:
                            component.retain_grad()
            if not self.party:
                self.finite(pi_loss, "Actor loss")
            self.opt_p.zero_grad(set_to_none=True)
            pi_loss.backward()
            average_gradients(self.policy.parameters(), bucket_cache=self.grad_buckets)
            grad_norm = nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
            nn.utils.clip_grad_value_(self.policy.parameters(), 0.1)
            if self.party:
                finite = (torch.isfinite(pi_loss.detach()) & torch.isfinite(grad_norm)).int()
                if self.workers > 1:
                    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                if not bool(finite):
                    self.actor_skips += 1
                    return {"imagination_robots": len(active), "pi_skipped_nonfinite": 1}
            else:
                self.finite(grad_norm, "Actor/goal encoder gradient")
            if gc_on:
                gradient_batches = self.gradient_batches(active, batches, states, all_s, all_a, goals, ctx,
                                                         r.detach(), done.detach(), cont.detach(), end_value.detach())
            self.opt_p.step()
            self.ema.update_parameters(self.policy)
        with self.timer.stage("value"):
            if self.party or self.uni_aligned or self.full_motion:
                weights = torch.ones_like(cont)
            else:
                weights = torch.cat([w / w.sum().clamp_min(1e-8) for w in cont.detach().split(ns, dim=1)], dim=1)
            value_loss, value_metrics = self.fit_value(v_in.detach(), v_mask, r.detach(), done.detach(), weights,
                                                       ns, caps, ids, [i for i, _, _ in active], gradient_batches)
        self.joint_updates += 1
        physical_survival = (1 - physical_done).detach().cumprod(0)[-1]
        average_reward = r.detach().mean()
        if self.uni_aligned:
            normalized = (r.detach() * cont.detach()).sum(0) / (h * self.bodies[0].mdp.max_step_reward)
            average_reward = torch.stack([item.mean() for item in normalized.split(ns)]).mean()
        elif self.clip_end_terminal:
            active_steps = cont.detach()
            average_reward = (r.detach() * active_steps).sum() / active_steps.sum().clamp_min(1)
        metrics = dict(pi_loss=pi_loss.detach(), pi_grad_norm=grad_norm.detach(), v_loss=value_loss,
                       imagined_reward=average_reward, imagined_survival=physical_survival.mean(),
                       imagination_robots=len(active))
        metrics.update(auxiliary_metrics)
        metrics.update(value_metrics)
        if self.v_clip:
            metrics["value_saturation"] = self.v_saturation.detach()
        if self.bound_value or self.v_clip or self.full_motion:
            metrics.update(value_bootstrap_raw=raw_end_value.mean(), value_bootstrap=end_value.detach().mean(),
                           value_bootstrap_clipped=bootstrap_clipped)
            for (b, ix, *_), ret in zip(batches, objective.detach().split(ns), strict=True):
                weight = cont[:, ix].detach()
                denom = weight.sum().clamp_min(1)
                metrics[f"imag/{b.spec.id}/base_reward"] = (base[:, ix].detach() * weight).sum() / denom
                if style is not None:
                    metrics[f"imag/{b.spec.id}/style_reward"] = (style[:, ix].detach() * weight).sum() / denom
                metrics[f"imag/{b.spec.id}/discounted_return"] = ret.mean()
                metrics[f"imag/{b.spec.id}/survival"] = physical_survival[ix].mean()
        return metrics

    def encode_actor_goal(self, reference, rotation, mask, robot):
        return self.policy.encode(orient_actor_goal(reference, rotation), mask, robot)

    def value_features(self, body, shared, frames, goal, ctx):
        shape = shared[0].shape[:-1]
        mobility = body.morph.expand(*shape, -1)
        joints = body.slots.mask.expand(*shape, -1)
        ref = body.motion.ref_state(frames)
        native = body.slots.native_state(shared)
        link_error = body.mdp.link_tracking_error(native, frames)
        missing = self.critic_body_dim - link_error.shape[-1]
        joint_error = body.slots.pack(ref[4]) - shared[4]
        context = ctx.expand(*shape, -1)
        extra = torch.cat((joint_error, F.pad(link_error, (0, missing)), context), -1)
        valid_links = F.pad(torch.ones_like(link_error), (0, missing))
        extra_mask = torch.cat((joints, valid_links, torch.ones_like(context)), -1)
        return self.value.features(shared, ref, goal, mobility, joints, extra, extra_mask)

    def self_imitation(self, batches, active, first_action, ctx, v_in, v_mask):
        losses, fractions = [], []
        for (robot, _, _), (body, ix, start, _, _) in zip(active, batches, strict=True):
            def end_value(native, frame):
                features, mask = self.value_features(body, body.slots.state(native), frame,
                                                     body.goals(frame, self.ng), ctx[ix])
                value = self.value(features, mask, robot)
                return value.clamp(-self.v_clip, self.v_clip) if self.v_clip else value

            with torch.no_grad():
                v0 = self.value(v_in[ix], v_mask[ix], robot)
                if self.v_clip:
                    v0 = v0.clamp(-self.v_clip, self.v_clip)
                weights, positive = imitation_weight(body, start, self.horizon, self.t["gamma"],
                                                     self.party["contact_reward"], v0, end_value,
                                                     self.party["sil_wmax"])
            error = (body.slots.unpack(first_action[ix]) - start["a"]) * body.env.scale
            losses.append((weights * error.square().mean(-1)).mean())
            fractions.append(positive)
        return torch.stack(losses).mean(), torch.stack(fractions).mean()

    def gradient_batches(self, active, batches, states, all_s, all_a, goals, ctx, r, d, cont, tail):
        result = []
        for (robot, _, _), (body, ix, _, frames, _) in zip(active, batches, strict=True):
            shared = tuple(s[:, ix].detach() for s in all_s)
            retained = tuple(torch.stack([(s[i].grad[ix] if s[i].grad is not None else torch.zeros_like(s[i][ix]))
                                          for s in states[1:-1]]) for i in range(len(shared)))
            action = body.slots.unpack(all_a[:, ix].detach())
            n = ix.stop - ix.start
            target, valid, scale = value_gradient_target(
                body, shared, retained, action, frames, r[:, ix], d[:, ix], cont[:, ix], tail[ix],
                self.t["gamma"], len(active)*n, self.party["contact_reward"])
            result.append(GradientFitBatch(
                robot, body, tuple(x[1:-1].flatten(0, 1) for x in shared), frames[1:-1].flatten(),
                goals[1:-1, ix].detach().flatten(0, 1), ctx[ix].expand(self.horizon-1, -1, -1).flatten(0, 1),
                target, valid, scale))
        return result

    def fit_gradient_batch(self, batches):
        counts = sizes(self.local_batch(self.party["v_gcons_n"]), len(batches))
        losses, errors, cosines = [], [], []
        for b, n in zip(batches, counts, strict=True):
            idx = torch.randint(len(b.frames), (min(max(1, n), len(b.frames)),), device=self.device)

            def features(state):
                return self.value_features(b.body, state, b.frames[idx], b.goal[idx], b.context[idx])

            def value(x, valid):
                return self.value(x, valid, b.robot)

            loss, err, cos = gradient_consistency(value, features, take(b.state, idx),
                                                 take(b.target, idx), b.valid[idx], b.scale)
            losses.append(loss)
            errors.append(err)
            cosines.append(cos)
        return torch.stack(losses).mean(), torch.stack(errors).mean(), torch.stack(cosines).mean()

    def imagined_reward(self, b, native, a, f, large, *, immune=None):
        post = take(native, slice(1, None))

        def rewards(*values):
            ss, aa = values[:-1], values[-1]
            p1 = take(ss, slice(1, None))
            if self.party:
                return b.mdp.reward(p1, f[1:], aa[1:], aa[:-1], w_contact=self.party["contact_reward"]), None
            if self.full_motion:
                return b.mdp.reward(p1, f[1:], aa[1:], aa[:-1], imagined=True), None
            base = b.mdp.reward(p1, f[1:], aa[1:], aa[:-1])
            if self.disc is None:
                return base, None
            p = take(ss, slice(None, -1))
            z = condition(b.morph, b.motion.phase[f[:-1]])
            fk = b.mdp.kin.forward(*ss)
            style = style_features(p, p1, take(fk, slice(None, -1)), take(fk, slice(1, None)),
                                   b.mdp.kin.style_indices, self.sim["ctrl_dt"])
            return base, self.disc.style(style, z)*self.sim["ctrl_dt"]*self.d["style_weight"]

        if large:
            # TorchScript can reorder saved tensors after profiling. Build the
            # tracking reward's autograd graph entirely during recomputation.
            base, style = checkpoint(rewards, *native, a, use_reentrant=self.full_motion)
        else:
            base, style = rewards(*native, a)
        if immune is not None:
            if self.getup["immune_probability"] == 1.0:
                return base, style, torch.zeros_like(base)
            logits = self.world.term_head(post, b.motion.ref_state(f[1:])).masked_fill(immune[None], -30.)
            return base, style, logits.sigmoid()
        return base, style, b.mdp.soft_termination(post, f[1:])

    def fit_value(self, x, mask, rewards, done, cont, robot_sizes, caps, ids, robots, gradient_batches=()):
        with torch.no_grad():
            norm_x, norm_mask = (x[..., :-1], mask[..., :-1]) if self.getup else (x, mask)
            if self.robot_norm:
                for robot, features, valid in zip(robots, norm_x.split(robot_sizes, 1), norm_mask.split(robot_sizes, 1),
                                                  strict=True):
                    self.value.norm.update(features, valid, robot)
            else:
                self.value.norm.update(norm_x, norm_mask)
            values = self.value(x, mask, ids)
            if not self.full_motion:
                values = values * self.value_std + self.value_mean
            gamma, lam = self.t["gamma"], self.t["lambda_return"]
            if self.getup:
                target = lambda_returns(rewards, done, values, gamma, lam).flatten()
            elif self.tracking_value_max is not None:
                target = lambda_returns(rewards, done, values, gamma, lam).clamp_max(self.tracking_value_max).flatten()
            elif self.v_clip:
                self.v_saturation.lerp_((values.abs() > self.v_clip).float().mean(), 0.02)
                target = party_value_targets(rewards, done, values, gamma, lam, self.v_clip,
                                             self.v_clip_raw).flatten()
            else:
                if caps is not None:
                    cap = torch.as_tensor(caps, device=self.device).expand_as(values)
                    targets = lambda_returns(rewards, done, values.minimum(cap), gamma, lam, cap)
                else:
                    targets = lambda_returns(rewards, done, values, gamma, lam)
                count = cont.sum()
                mean = (targets * cont).sum() / count.clamp_min(1)
                var = ((targets - mean).square() * cont).sum() / count.clamp_min(1)
                mean, var, count = merge_moments(mean, var, count)
                if self.uni_aligned:
                    # Uni uses the sample standard deviation over all imagined rows.
                    var = (var * count / (count - 1).clamp_min(1)).clamp_min(1e-4)
                ema = 0.01 if self.joint_updates else 1.
                self.value_mean.lerp_(mean, ema)
                self.value_std.copy_(((1-ema)*self.value_std.square() + ema*var).sqrt().clamp_min(1e-2))
                target = ((targets-self.value_mean)/self.value_std).clamp(-20, 20).flatten()
        x, mask, weights = x[:-1].flatten(0, 1), mask[:-1].flatten(0, 1), cont.flatten()
        row_robots = ids.repeat(self.horizon)
        losses, consistency, cosines = [], [], []
        minibatch_args = (self.horizon, robot_sizes, self.t["value_minibatches"], self.device)
        fixed_batches = tuple(value_minibatches(*minibatch_args)) if self.full_motion else None
        for epoch in range(self.t["value_epochs"]):
            batches = fixed_batches if fixed_batches is not None else value_minibatches(*minibatch_args)
            for parts in batches:
                lengths = [len(part) for part in parts]
                idx = torch.cat(parts)
                prediction = self.value(x[idx], mask[idx], row_robots[idx])
                if self.v_clip:
                    prediction = prediction * self.value_std + self.value_mean
                    if not self.v_clip_raw:
                        prediction = prediction.clamp(-self.v_clip, self.v_clip)
                error = (prediction - target[idx]).square()
                loss = torch.stack([
                    (w * e).sum() / w.sum().clamp_min(1e-8)
                    for e, w in zip(error.split(lengths), weights[idx].split(lengths), strict=True)
                ]).mean()
                total = loss
                if gradient_batches and epoch < self.party["v_gcons_epochs"]:
                    gradient_loss, err, cos = self.fit_gradient_batch(gradient_batches)
                    total = total + self.party["v_gcons"] * gradient_loss
                    consistency.append(err)
                    cosines.append(cos)
                self.value_updates += self.fit_step(total, self.value, self.opt_v, 1.0, self.v_guard, "Value",
                                                    guard_loss=loss)
                losses.append(loss.detach())
        metrics = {}
        if consistency:
            metrics = {"value_gradient_error": torch.stack(consistency).mean(),
                       "value_gradient_cosine": torch.stack(cosines).mean()}
        return (losses[-1] if self.uni_aligned else torch.stack(losses).mean()), metrics

    def total_sim_steps(self):
        totals = self.previous_sim_steps.copy()
        for index, body in zip(self.active_robot_indices, self.bodies, strict=True):
            totals[index] += (body.env.sim_steps // body.env.n) * self.cfg["robots"][index]["num_envs"]
        return totals

    def checkpoint(self):
        result = dict(format=1, iteration=self.iteration, slots=self.slots, config=self.cfg,
                      manifest_sha256=self.manifest_hash, w_updates=self.w_updates, joint_updates=self.joint_updates,
                      value_updates=self.value_updates, step_accumulator=self.step_accumulator,
                      sim_steps=self.total_sim_steps(),
                      policy_resume_iteration=self.policy_resume_iteration,
                      value_mean=self.value_mean, value_std=self.value_std)
        for key in ("world", "policy", "value", "ema", "opt_w", "opt_p", "opt_v"):
            result[key] = getattr(self, key).state_dict()
        if self.disc is not None:
            result["disc"], result["opt_d"] = self.disc.state_dict(), self.opt_d.state_dict()
        if self.partymimic_sampling or self.uni_aligned:
            result["sampler_stats"] = self.sampler_stats
        if self.stubborn:
            env = self.bodies[0].env
            result["stubborn_control_steps"] = self.stubborn_previous_control_steps + env.sim_steps // env.n
            result["stubborn_sampler_stats"] = {
                body.spec.id: body.env.reset_sampler.state_dict() for body in self.bodies
            }
            if self.ppo is not None:
                result["stubborn_ppo_optimizer"] = self.ppo.algorithm.optimizer.state_dict()
        elif self.hybrid_sampling:
            result["hybrid_sampler_stats"] = {
                body.spec.id: body.env.reset_sampler.state_dict() for body in self.bodies
            }
        if self.v_clip:
            result["v_saturation"] = self.v_saturation
        if self.party:
            result["party_progress"] = dict(lr_decay_start=self.lr_decay_start, actor_skips=self.actor_skips)
        for key, guard in (("wm_guard", self.w_guard), ("v_guard", self.v_guard)):
            if guard is not None:
                result[key] = guard.state_dict()
        return result

    def save(self):
        target = self.output / "checkpoint.pt"
        self.save_sampler_stats()
        if self.stubborn:
            for body in self.bodies:
                body.env.reset_sampler.flush()
        if self.rank != 0:
            return target
        tmp = target.with_suffix(".partial")
        torch.save(self.checkpoint(), tmp)
        tmp.replace(target)
        if self.t.get("archive_checkpoints", False):
            archive = self.output / "checkpoints"
            archive.mkdir(exist_ok=True)
            os.link(target, archive / f"iter_{self.iteration:06d}.pt")
        return target

    def resume(self, path, *, state=None):
        if state is None:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=bool(self.stubborn or self.getup))
        if (state["manifest_sha256"] != self.manifest_hash or state["slots"] != self.slots
                or [r["id"] for r in state["config"]["robots"]] != [r["id"] for r in self.cfg["robots"]]):
            raise ValueError("Checkpoint dataset, slot map, or robot order differs")
        old = dict(state["config"], training=normalize_training(state["config"]["training"]))
        new_getup = self.getup and not old.get("getup")
        if (self.getup and old.get("stubborn")) or (old.get("getup") and not self.getup):
            raise ValueError("Resume Get-up from the tracking baseline or from a Get-up checkpoint")
        if old["training"].get("recipe", "legacy") != self.t.get("recipe", "legacy"):
            raise ValueError("The training recipe changes Value targets and optimizer state. Use a matching checkpoint.")
        if old["training"].get("ref_encoder", "mlp") != self.policy.ref_encoder:
            raise ValueError("Checkpoint Actor reference encoder differs; use a matching checkpoint")
        if old["training"].get("sensor_only", False) != self.sensor_only:
            raise ValueError("Checkpoint Actor uses a different proprio/goal layout; start a fresh run")
        if old["training"].get("uni_aligned", False) != self.uni_aligned:
            raise ValueError("The Uni-aligned Actor and Value use different inputs; start a fresh run")
        if bool(old.get("partymimic")) != bool(self.party):
            raise ValueError("The PartyMimic benchmark recipe changes policy and optimizer layout; start a fresh run")
        old_norm = old["training"].get("observation_normalization", "clean")
        new_norm = self.t.get("observation_normalization", "clean")
        migrate_norm = old_norm != new_norm
        if migrate_norm and not (old_norm == "clean" and new_norm == "noisy" and
                self.t.get("resume_observation_noise_variance", False) and self.t["observation_noise"] and
                self.t.get("observation_noise_profile") == "uni_official"):
            raise ValueError("Changing observation-normalization mode requires a fresh run, or the "
                             "uni_official additive-noise statistics migration")
        if (old["dataset"].get("shard_iterations", 1) != self.rotation_interval
                or old["dataset"].get("shards_per_batch", 1) != self.cfg["dataset"].get("shards_per_batch", 1)
                or old["dataset"].get("shared_lie_resets", False) != self.cfg["dataset"].get("shared_lie_resets", False)
                or old["training"].get("root_tracking", False) != self.root_tracking
                or old["training"].get("robot_specific_normalization", False) != self.robot_norm
                or old["sim"].get("uni_domain_randomization", False) != self.sim.get("uni_domain_randomization", False)
                or old["sim"].get("normalize_action_effort", False) != self.sim.get("normalize_action_effort", False)
                or old["sim"]["action_clip"] != self.sim["action_clip"]
                or old["world_model"]["structured"] != self.w["structured"]):
            raise ValueError("Checkpoint data sampling, control, or model layout differs")
        if new_getup:
            self.world.term_head.initialize_from_tracking_thresholds()
            state["world"].update({f"term_head.{key}": value for key, value
                                   in self.world.term_head.state_dict().items()})
            state["value"]["net.0.weight"] = F.pad(state["value"]["net.0.weight"], (0, 1))
        for key in ("world", "policy", "value", "ema"):
            getattr(self, key).load_state_dict(state[key])
        if not new_getup:
            for key in ("opt_w", "opt_p", "opt_v"):
                getattr(self, key).load_state_dict(state[key])
        if self.disc is not None and "disc" in state:
            self.disc.load_state_dict(state["disc"])
            self.opt_d.load_state_dict(state["opt_d"])
        if migrate_norm:
            include_additive_observation_variance(self.policy, self.bodies)
            include_additive_observation_variance(self.ema.module, self.bodies)
            if self.rank == 0:
                print("Adapted online and EMA observation variances for uniform sensor noise; "
                      "weights, optimizer states, means and counts restored", flush=True)
        for key in ("iteration", "w_updates", "joint_updates", "value_updates", "step_accumulator"):
            setattr(self, key, state[key])
        if new_getup:
            self.step_accumulator = 0.0
            if self.rank == 0:
                print("Get-up warm start: new fall head, zero-initialized Value immune input, fresh Adam states",
                      flush=True)
        self.value_mean.copy_(state["value_mean"])
        self.value_std.copy_(state["value_std"])
        if self.v_clip and "v_saturation" in state:
            self.v_saturation.copy_(state["v_saturation"])
        for key, guard in (("wm_guard", self.w_guard), ("v_guard", self.v_guard)):
            if guard is not None and key in state:
                guard.load_state_dict(state[key])
        if self.partymimic_sampling or self.uni_aligned:
            if self.reset_sampling == old["dataset"].get("reset_sampling"):
                self.sampler_stats = state.get("sampler_stats", {})
                for body in self.bodies:
                    self.restore_sampler(body.env.reset_sampler, body.spec.id)
                    if self.uni_aligned:
                        body.env.reset_for_training()
            elif self.rank == 0:
                print("Reset sampling changed; starting fresh sampler statistics", flush=True)
        if self.stubborn:
            self.stubborn_previous_control_steps = state.get("stubborn_control_steps", 0)
            sampler_stats = state.get("stubborn_sampler_stats")
            if sampler_stats is not None:
                for body in self.bodies:
                    body.env.reset_sampler.load_state_dict(sampler_stats[body.spec.id])
                    body.env.reset_for_training()
            if self.ppo is not None and "stubborn_ppo_optimizer" in state:
                self.ppo.optimizer_state = state["stubborn_ppo_optimizer"]
            if old.get("stubborn") is None:
                # The source critic values SuperMimic rewards. Reuse its input
                # normalization and trunk. Learn a new output for the new reward.
                final = self.value.net[-1]
                with torch.no_grad():
                    final.weight.zero_()
                    final.bias.zero_()
                self.opt_v = self.optimizer(self.value, [self.value.net], "muon", betas=(0.9, 0.999))
        elif self.hybrid_sampling and not new_getup and "hybrid_sampler_stats" in state:
            for body in self.bodies:
                body.env.reset_sampler.load_state_dict(state["hybrid_sampler_stats"][body.spec.id])
                body.env.reset_for_training()
        if self.party:
            progress = state.get("party_progress", {})
            self.lr_decay_start = progress.get("lr_decay_start")
            self.actor_skips = progress.get("actor_skips", 0)
        self.previous_sim_steps = state["sim_steps"]
        self.policy_resume_iteration = state.get("policy_resume_iteration", 0)
        before, after = collection_settings(old["training"]), collection_settings(self.t)
        changed = {key: (before[key], value) for key, value in after.items() if before[key] != value}
        changed.update({key: (old["sim"].get(key), self.sim.get(key))
                        for key in ("robustness", "lie_down_reset_prob")
                        if old["sim"].get(key) != self.sim.get(key)})
        if changed and self.ppo is None:
            warmup = self.t.get("resume_world_model_warmup_iterations", self.t["world_model_warmup_iterations"])
            self.policy_resume_iteration = max(self.policy_resume_iteration, self.iteration + warmup)
            if self.rank == 0:
                print(f"Collection changes {changed}; W-only adaptation until iteration "
                      f"{self.policy_resume_iteration}", flush=True)
        if self.rank == 0:
            print(f"Resuming after iteration {self.iteration}", flush=True)

    def worker_report(self):
        report = dict(rank=self.rank, device=str(self.device), phases=self.timer.report(),
                      first_updates_wall_seconds=self.compile_seconds, robots={})
        if self.device.type == "cuda":
            report["peak_torch_vram_mib"] = max(self.timer.reserved_mib.values(), default=0)
            free, total = torch.cuda.mem_get_info(self.device)
            report["device_used_mib_including_warp_and_other_processes"] = (total-free) / 2**20
        for b in self.bodies:
            resets, lying = b.env.reset_counts.tolist()
            report["robots"][b.spec.id] = dict(native_joints=b.spec.J,
                replay_bytes=b.replay.storage_bytes if b.replay is not None else 0,
                num_envs=b.env.n, replay_rows=b.replay.size if b.replay is not None else 0,
                sim_transitions=b.env.sim_steps,
                terminated=int(b.terminated), truncated=int(b.truncated),
                resets=resets, lying_resets=lying, lying_ratio=lying/max(1, resets),
                last_step_base_reward=float(b.last_reward), mjwarp_init_seconds=b.env.sim_compile_seconds,
                rollout=b.rollout_returns.take_window(),
                train_source_clips=b.motion.training_clip_count)
            if b.env.robustness:
                report["robots"][b.spec.id]["training_pushes"] = int(b.env.push_count)
                trials, successes = b.env.recovery_counts.tolist()
                report["robots"][b.spec.id].update(getup_trials=trials, getup_successes=successes)
            if self.stubborn:
                report["robots"][b.spec.id]["stubborn"] = dict(zip(
                    ("above_threshold_steps", "sampled_terminations", "returns_below_threshold"),
                    b.env.stubborn_counts.tolist(), strict=True))
            if self.getup:
                pushes, downward = b.env.getup_push_counts.tolist()
                report["robots"][b.spec.id]["getup"] = dict(stage=b.env.getup_stage,
                    immune_fraction=float(b.env.getup_immune.float().mean()), pushes=pushes,
                    downward_pushes=downward, invalid_resets=int(b.env.getup_push_invalid_states))
            if b.env.clip_starts_to_cover is not None:
                report["robots"][b.spec.id].update(clip_starts_covered=int(b.env.clip_starts_covered),
                                                   clip_starts_in_partition=len(b.env.clip_starts_to_cover))
            if b.env.reset_sampler is not None:
                report["robots"][b.spec.id]["reset_sampler"] = b.env.reset_sampler.report()
            if self.device.type == "cuda" and b.env.check_warp_capacity:
                report["robots"][b.spec.id].update(mjwarp_peak_constraints=int(b.env.peak_constraints),
                                                   mjwarp_peak_contacts=int(b.env.peak_contacts),
                                                   mjwarp_peak_collision_pairs=int(b.env.peak_collision_pairs))
        return report

    def report(self, metrics):
        metrics = average_metrics(metrics)
        local = self.worker_report()
        workers = [local]
        if self.workers > 1:
            workers = [None] * self.workers
            dist.all_gather_object(workers, local)
        if self.rank != 0:
            return None
        metrics = {key: float(value) for key, value in metrics.items()}
        if self.stubborn:
            for body in self.bodies:
                prefix = f"wm/{body.spec.id}"
                total = metrics.pop(f"{prefix}/above_threshold_error_sum", None)
                if total is not None:
                    key = f"{prefix}/above_threshold_windows"
                    count = metrics[key]
                    if count:
                        metrics[f"{prefix}/step8_above_threshold"] = total / count
                    metrics[key] = count * self.workers
        # Rejected non-finite losses have skip counts, and must not enter JSON or TensorBoard.
        metrics = {key: value for key, value in metrics.items() if math.isfinite(value)}
        report = dict(iteration=self.iteration, w_updates=self.w_updates, joint_updates=self.joint_updates,
                      value_updates=self.value_updates, elapsed_seconds=time.perf_counter()-self.start_clock,
                      policy_warmup_remaining=max(0, self.policy_resume_iteration-self.iteration),
                      discriminator_enabled=self.disc is not None,
                      action_noise_std=self.t["action_noise"],
                      collect_det_frac=(1.0 if self.t["action_noise"] == 0.0
                                        else self.t.get("collect_det_frac", 0.0)),
                      clean_action_record=self.t.get("clean_action_record", False),
                      observation_normalization_noisy=self.noisy_observation_normalization,
                      imagination_observation_noise=self.noisy_imagination and self.ppo is None,
                      lr=float(self.opt_w.param_groups[0]["lr"]), world_size=self.workers, workers=workers)
        for name, guard in (("wm", self.w_guard), ("value", self.v_guard)):
            if guard is not None:
                report[f"{name}_updates_skipped"] = guard.skipped
                report[f"{name}_guard_loss_ema"] = guard.loss_ema
        if self.party:
            report["policy_lr"] = float(self.opt_p.param_groups[0]["lr"])
            report["actor_updates_skipped"] = self.actor_skips
        if self.stubborn:
            env = self.bodies[0].env
            report["stubborn_control_steps_per_env"] = self.stubborn_previous_control_steps + env.sim_steps // env.n
            report["stubborn_optimizer"] = "ppo" if self.ppo is not None else "world_model"
            if self.ppo is not None:
                report["lr"] = self.ppo.algorithm.optimizer.param_groups[0]["lr"]
                report["action_noise_std"] = self.stubborn["ppo"]["exploration_std"]
                report["collect_det_frac"] = 0.0
        if self.shards is not None:
            batch_count = len(self.shards.batches)
            batches_started = (self.iteration - 1) // self.rotation_interval + 1
            report["seed_shard"] = self.shards.batch_name(self.shard)
            report["seed_shards_seen"] = self.shards.batches[min(batch_count, batches_started) - 1].stop
            report["seed_batch"] = self.shard + 1
            report["seed_pass"] = (batches_started - 1) // batch_count + 1
        report.update({k: v for k, v in local.items() if k not in ("rank", "device", "robots")})
        report.update(metrics)
        report["robots"] = {}
        total_steps_by_robot = self.total_sim_steps()
        for index, b in zip(self.active_robot_indices, self.bodies, strict=True):
            total_steps = total_steps_by_robot[index]
            robot = b.spec.id
            rows = [worker["robots"][robot] for worker in workers]
            totals = {key: sum(row[key] for row in rows) for key in
                      ("num_envs", "replay_bytes", "terminated", "truncated", "resets", "lying_resets")}
            reward = sum(row["last_step_base_reward"] * row["num_envs"] for row in rows) / totals["num_envs"]
            report["robots"][robot] = local["robots"][robot] | totals | dict(
                sim_transitions=total_steps, last_step_base_reward=reward,
                rollout=summarize_returns([row["rollout"] for row in rows]),
                lying_ratio=totals["lying_resets"] / max(1, totals["resets"]),
                mjwarp_init_seconds=max(row["mjwarp_init_seconds"] for row in rows))
            if b.env.robustness:
                for key in ("training_pushes", "getup_trials", "getup_successes"):
                    report["robots"][robot][key] = sum(row[key] for row in rows)
            if self.stubborn:
                report["robots"][robot]["stubborn"] = {
                    key: sum(row["stubborn"][key] for row in rows) for key in rows[0]["stubborn"]
                }
            if self.getup:
                counts = [row["getup"] for row in rows]
                report["robots"][robot]["getup"] = dict(
                    stage=counts[0]["stage"],
                    immune_fraction=sum(entry["immune_fraction"] * row["num_envs"]
                                        for entry, row in zip(counts, rows, strict=True)) / totals["num_envs"],
                    **{key: sum(entry[key] for entry in counts)
                       for key in ("pushes", "downward_pushes", "invalid_resets")})
            if "clip_starts_covered" in rows[0]:
                covered = sum(row["clip_starts_covered"] for row in rows)
                planned = sum(row["clip_starts_in_partition"] for row in rows)
                report["robots"][robot]["clip_start_coverage"] = covered / planned
            if "reset_sampler" in rows[0]:
                report["robots"][robot]["reset_sampler"] = dict(
                    bins=rows[0]["reset_sampler"]["bins"],
                    max_probability_over_uniform=max(row["reset_sampler"]["max_probability_over_uniform"]
                                                     for row in rows))
                if self.cover_sampling:
                    report["robots"][robot]["reset_sampler"]["priority_clusters"] = rows[0]["reset_sampler"][
                        "priority_clusters"]
            if self.device.type == "cuda" and b.env.check_warp_capacity:
                for key in ("mjwarp_peak_constraints", "mjwarp_peak_contacts", "mjwarp_peak_collision_pairs"):
                    report["robots"][robot][key] = max(row[key] for row in rows)
        with (self.output / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(report, allow_nan=False) + "\n")
        if self.writer is not None:
            log_scalars(self.writer, report)
        episode_returns = []
        episode_key = "uni_episode_return" if self.uni_aligned else "normalized_episode_return"
        episode_label = "episode return"
        if self.getup:
            if self.getup["immune_probability"] == 1.0:
                episode_key, episode_label = "immune_episode_return", "immune episode return"
            else:
                episode_key, episode_label = "nonimmune_episode_return", "non-immune episode return"
        for robot, row in report["robots"].items():
            value = row["rollout"][episode_key]
            if value is not None:
                episode_returns.append(f"{robot}={value:.4f}")
        print(f"iter {self.iteration}/{self.t['iterations']} | W {self.w_updates} | joint {self.joint_updates} | "
              + " ".join(f"{k}={float(v):.4g}" for k, v in metrics.items())
              + (f" | {episode_label} " + " ".join(episode_returns) if episode_returns else ""), flush=True)
        return report

    def schedule_learning_rates(self, iteration):
        lr = self.lr()
        multiplier = 1.0
        if self.party:
            deadline = self.party["lr_decay_by"]
            if self.lr_decay_start is None and deadline > 0 and iteration >= deadline:
                self.lr_decay_start = iteration
            multiplier = self.party["pi_lr_mult"]
            if self.lr_decay_start is not None:
                fraction = min(1.0, (iteration - self.lr_decay_start) / self.party["lr_decay_len"])
                multiplier += (1.0 - multiplier) * fraction
        for optimizer, rate in ((self.opt_w, lr), (self.opt_v, lr), (self.opt_p, lr * multiplier)):
            for group in optimizer.param_groups:
                if torch.is_tensor(group["lr"]):
                    group["lr"].fill_(rate)
                else:
                    group["lr"] = rate

    def maybe_decay_policy(self, report):
        if not self.party or self.lr_decay_start is not None:
            return
        trigger = False
        if self.rank == 0:
            rewards = [row["rollout"]["executed_episode_reward"] for row in report["robots"].values()]
            trigger = (self.party["lr_decay_ret"] > 0 and all(v is not None for v in rewards)
                       and sum(rewards) / len(rewards) >= self.party["lr_decay_ret"])
        if broadcast_object(trigger):
            self.lr_decay_start = self.iteration

    def train(self):
        start_iteration, end_iteration = self.iteration, self.t["iterations"]
        if start_iteration >= end_iteration:
            raise ValueError(f"Training end iteration must exceed the current iteration {start_iteration}")
        if self.rank == 0:
            (self.output / "resolved_config.json").write_text(json.dumps(self.cfg, indent=2))
            (self.output / "robot_layout.json").write_text(json.dumps({
                "slots": self.slots, "manifest_sha256": self.manifest_hash,
                "robots": [dict(b.spec.metadata(), verified_lying_poses=b.motion.reset_report,
                                mask=b.slots.mask.tolist(), morphology=b.morph.tolist()) for b in self.bodies]}, indent=2))
            if self.ppo is None:
                print(f"Collecting {self.t['initial_collect_steps']} initial control steps", flush=True)
        if self.ppo is None:
            with self.timer.stage("collect"):
                self.collect(self.t["initial_collect_steps"])
            if self.rank == 0 and not self.iteration and self.t["world_model_warmup_iterations"]:
                print("Initial collection complete; warming up the shared W", flush=True)
        for i in range(start_iteration, end_iteration):
            metrics = self.ppo.update() if self.ppo is not None else self.world_training_iteration(i)
            self.iteration = i + 1
            if (self.iteration % self.t["log_every"] == 0 or self.iteration == end_iteration
                    or i in (start_iteration, self.t["world_model_warmup_iterations"])):
                report = self.report(metrics)
                self.maybe_decay_policy(report)
            if self.iteration % self.t["checkpoint_every"] == 0 and self.iteration != end_iteration:
                self.save()
        target = self.save()
        if self.rank == 0:
            (self.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        if self.workers > 1:
            dist.barrier()
        return target

    def world_training_iteration(self, i):
        self.rotate_shard(i)
        self.schedule_learning_rates(i)
        if self.cover_sampling:
            if self.shards is None:
                residence = i
            else:
                cycle = i // (self.rotation_interval * len(self.shards.batches))
                residence = cycle*self.rotation_interval + i % self.rotation_interval
            for body in self.bodies:
                body.env.reset_sampler.tick(residence)
        if self.getup:
            for body in self.bodies:
                body.env.set_getup_iteration(i)
            n = 1
            self.step_accumulator += self.t["update_to_data_ratio"]
        else:
            self.step_accumulator += 1/self.t["update_to_data_ratio"]
            n = int(self.step_accumulator)
            self.step_accumulator -= n
        with self.timer.stage("collect"):
            self.collect(n)
        if self.getup:
            if self.step_accumulator < 1:
                return {}
            self.step_accumulator -= 1
        with self.timer.stage("wm"):
            start = time.perf_counter()
            updates = self.w["updates_per_iteration"]
            report_recovery = self.stubborn and ((i + 1) % self.t["log_every"] == 0
                or i + 1 == self.t["iterations"] or (i == self.iteration and "wm_first_iteration" not in self.compile_seconds))
            for update in range(updates):
                metrics = self.update_w(report_recovery=report_recovery and update == updates - 1)
            if "wm_first_iteration" not in self.compile_seconds:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                self.compile_seconds["wm_first_iteration"] = time.perf_counter()-start
        if i >= max(self.t["world_model_warmup_iterations"], self.policy_resume_iteration):
            if self.disc is not None:
                with self.timer.stage("discriminator"):
                    metrics.update(self.update_d())
            start = time.perf_counter()
            metrics.update(self.update_policy_value())
            if "joint_first_iteration" not in self.compile_seconds:
                if self.device.type == "cuda":
                    torch.cuda.synchronize()
                self.compile_seconds["joint_first_iteration"] = time.perf_counter()-start
        return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path,
                    help="Configuration file. By default, use the resume checkpoint or stage2/config.yaml.")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--inherit-resume-config", action="store_true",
                    help="Use the checkpoint's configuration as the base for --config")
    ap.add_argument("--robots", nargs="+", help="Select one or more configured robots")
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--warmup", type=int)
    ap.add_argument("--v_clip", "--v-clip", type=float, help="Clip Value bootstrap to this magnitude")
    ap.add_argument("--v_clip_raw", "--v-clip-raw", action=argparse.BooleanOptionalAction,
                    help="Use raw Value outputs for lambda targets and the critic loss")
    ap.add_argument("--wm_guard", "--wm-guard", type=float, help="Skip W updates above this loss-EMA ratio")
    ap.add_argument("--v_guard", "--v-guard", type=float, help="Skip Value updates above this loss-EMA ratio")
    ap.add_argument("--action_noise", "--action-noise", type=float, help="Collection action noise standard deviation")
    ap.add_argument("--tensorboard", action="store_true", help="Write run/tensorboard event files on rank 0")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, help="Override torch.compile in the config")
    args = ap.parse_args()
    if args.inherit_resume_config and args.resume is None:
        ap.error("--inherit-resume-config requires --resume CHECKPOINT")
    state = None
    if args.resume is not None and (args.config is None or args.inherit_resume_config):
        state = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)
    base = deepcopy(state["config"]) if state is not None else None
    if args.config is not None:
        cfg = load_config(args.config, base=base)
    elif base is not None:
        cfg = base
    else:
        cfg = load_config(project_path("stage2/config.yaml"))
    if args.robots:
        requested = set(args.robots)
        cfg["robots"] = [r for r in cfg["robots"] if r["id"] in requested]
        if {r["id"] for r in cfg["robots"]} != requested:
            ap.error("--robots includes an unconfigured ID")
    overrides = dict(iterations=args.iterations, world_model_warmup_iterations=args.warmup,
                     v_clip=args.v_clip, v_clip_raw=args.v_clip_raw, wm_guard=args.wm_guard,
                     v_guard=args.v_guard, action_noise=args.action_noise)
    for key, value in overrides.items():
        if value is not None:
            cfg["training"][key] = value
    if args.compile is not None:
        cfg["world_model"]["compile"] = args.compile
    if state is not None and cfg["training"]["iterations"] <= state["iteration"]:
        ap.error(f"--iterations must exceed the checkpoint iteration {state['iteration']}")
    requested = args.device or ("cuda:0" if cfg["sim"]["backend"] == "mjwarp" else "cpu")
    with ExitStack() as stack:
        device = stack.enter_context(training_device(requested))
        output = None
        writer = None
        if rank() == 0:
            output = (args.output or project_path(time.strftime("runs/seed_%Y%m%d_%H%M%S"))).resolve()
            output.mkdir(parents=True, exist_ok=False)
            if args.tensorboard:
                from torch.utils.tensorboard import SummaryWriter
                writer = stack.enter_context(SummaryWriter(log_dir=str(output / "tensorboard")))
        output = broadcast_object(output)
        start_iteration = 0
        if state is not None:
            start_iteration = state["iteration"]
        elif args.resume and cfg["dataset"].get("packed_index"):
            start_iteration = torch.load(args.resume, map_location="cpu", weights_only=True, mmap=True)["iteration"]
        learner = Learner(cfg, device, output, writer=writer, start_iteration=start_iteration)
        if args.resume:
            learner.resume(args.resume, state=state)
        checkpoint_path = learner.train()
        if rank() == 0:
            print("Saved", checkpoint_path, flush=True)


if __name__ == "__main__":
    main()
