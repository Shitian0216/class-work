"""Shared world model, policy and value networks."""
import torch
from torch import nn

from . import network_base as uni
from .geometry import invariant_features, mat_to_6d, matmul, matvec, yaw_mat
from .network_base import RunningNorm, mlp, run_mlp

from .attention import XAttnEncoder
from .config import normalize_training
from .distributed_ops import is_distributed

from .distributed import merge_moments
from .getup import GetupTerminationHead
from .seed import PHASES
from .task import KEYPOINT_OBS_DIM, STYLE_DIM, observation_dim


def ones(mask, n):
    return torch.ones((*mask.shape[:-1], n), dtype=mask.dtype, device=mask.device)


def obs_mask(mask, dim):
    return torch.cat((mask, mask, ones(mask, 6), mask, ones(mask, dim - 3*mask.shape[-1] - 6)), -1)


def goal_mask(mask):
    return torch.cat((ones(mask, 15), mask, mask), -1)


class SharedNorm(RunningNorm):
    """Upstream running norm with global moments and optional feature masks."""
    @torch.no_grad()
    def update(self, x, mask=None):
        if mask is None and not is_distributed():
            return super().update(x)
        x = x.float()
        if mask is None:
            x = x.reshape(-1, x.shape[-1])
            var, mean = torch.var_mean(x, dim=0, unbiased=False)
            count = self.count.new_tensor(x.shape[0])
        else:
            mask = mask.expand_as(x).reshape(-1, x.shape[-1])
            x = x.reshape_as(mask)
            count = mask.sum(0)
            if self.count.ndim == 0:
                # A per-transition mask gives every feature the same count.
                count = count[0]
            mean = (x * mask).sum(0) / count.clamp_min(1)
            var = ((x - mean).square() * mask).sum(0) / count.clamp_min(1)
        mean, var, count = merge_moments(mean, var, count)
        total = self.count + count
        denom = total.clamp_min(1)
        delta = mean - self.mean
        new_mean = self.mean + delta * count / denom
        new_var = (self.var * self.count + var * count + delta.square() * self.count * count / denom) / denom
        live = (self.count < self.max_count) & (count > 0)
        self.mean.copy_(torch.where(live, new_mean, self.mean))
        self.var.copy_(torch.where(live, new_var, self.var))
        self.count.copy_(torch.where(live, total, self.count))


class MaskedNorm(SharedNorm):
    def __init__(self, dim, no_sync=False):
        super().__init__(dim)
        self.count = torch.zeros(dim)
        self.no_sync = no_sync

    @torch.no_grad()
    def update(self, x, mask=None, robot=None):
        super().update(x, mask)

    def forward(self, x, robot=None):
        return super().forward(x)


class RobotNorm(nn.Module):
    """One running statistic per robot. Static morphology and masks pass through."""

    def __init__(self, dim, nrobots, *, static=0, no_sync=False):
        super().__init__()
        self.features = dim - static
        self.static = static
        self.bodies = nn.ModuleList([MaskedNorm(self.features, no_sync) for _ in range(nrobots)])

    @torch.no_grad()
    def update(self, x, mask, robot):
        self.bodies[robot].update(x[..., :self.features], mask[..., :self.features])

    def forward(self, x, robot):
        if robot is None:
            raise ValueError("Robot-specific normalization requires a robot index")
        mean = torch.stack([norm.mean for norm in self.bodies])[robot]
        std = torch.stack([norm.std() for norm in self.bodies])[robot]
        normalized = (x[..., :self.features] - mean) / std
        if self.static:
            return torch.cat((normalized, x[..., self.features:]), -1)
        return normalized


class WorldModel(uni.WorldModel):
    def __init__(self, cfg, j, nrobots, dt, morph_dim, *, robot_norm=False, payload=False,
                 bf16_forward=False, learn_termination=False):
        self.bf16_forward = bf16_forward
        # Base context (friction, zero offsets, COM), morphology, valid joints.
        self.payload = payload
        super().__init__(cfg["hidden"], j, j + 4 + 2*payload + morph_dim + j, cfg["structured"], dt)
        self.in_norm = (RobotNorm(self.in_dim, nrobots, static=morph_dim+j, no_sync=cfg["no_sync"])
                        if robot_norm else MaskedNorm(self.in_dim, cfg["no_sync"]))
        self.body_targets = nn.ModuleList([SharedNorm(self.out_dim, eps=1e-4) for _ in range(nrobots)])
        self.body_increments = nn.ModuleList([SharedNorm(self.out_dim, eps=1e-4) for _ in range(nrobots)]) if self.structured else None
        for mod in self.body_targets:
            mod.no_sync = cfg["no_sync"]
        if self.body_increments:
            for mod in self.body_increments:
                mod.no_sync = cfg["no_sync"]
        floor = [3e-3]*3 + [5e-3]*3 + [2e-2]*3 + [5e-2]*3 + [3e-3]*j + [5e-2]*j
        self.register_buffer("err_floor", torch.tensor(floor))
        self.term_head = GetupTerminationHead() if learn_termination else None

    def input_mask(self, mask, morph):
        return torch.cat((ones(mask, 13), mask, mask, mask, ones(mask, 1), mask,
                          ones(mask, 3 + 2*self.payload + morph.shape[-1] + mask.shape[-1])), -1)

    @staticmethod
    def delta_mask(mask):
        return torch.cat((ones(mask, 12), mask, mask), -1)

    @torch.no_grad()
    def observe(self, b, s, a, s1, context, morph, mask, *, live=None):
        features = self.inputs(s, a, torch.cat((context, morph, mask), -1))
        input_mask = self.input_mask(mask, morph)
        if live is not None:
            input_mask = input_mask * live
        self.in_norm.update(features, input_mask, b)
        self.body_targets[b].update(self.targets(s, s1), live)
        if self.body_increments is not None:
            self.body_increments[b].update(self.increments(s, s1), live)

    def scales(self, ids):
        mean = torch.stack([n.mean for n in self.body_targets])[ids]
        std = torch.stack([n.std() for n in self.body_targets])[ids]
        inc = self.body_targets if self.body_increments is None else self.body_increments
        err_std = torch.stack([n.std().maximum(self.err_floor) for n in inc])[ids]
        return mean, std, err_std

    def step(self, state, action, context, morph, mask, mean, std, robot=None):
        x = self.inputs(state, action * mask, torch.cat((context, morph, mask), -1))
        x = self.in_norm(x, robot) * self.input_mask(mask, morph)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.bf16_forward):
            prediction = run_mlp(self.net, x).float()
        delta = (prediction * std + mean) * self.delta_mask(mask)
        return self.integrate(state, delta)


class Policy(uni.Policy):
    def __init__(self, cfg, j, clip, nrobots=1):
        cfg = normalize_training(cfg)
        self.ref_encoder = cfg.get("ref_encoder", "mlp")
        self.goal_frames = cfg["goal_frames"]
        self.sensor_only = cfg.get("sensor_only", False)
        self.goal_frame_dim = (6 if self.sensor_only else 15) + 2*j
        self.goal_size = self.goal_frames * self.goal_frame_dim
        self.obs_err = KEYPOINT_OBS_DIM if cfg.get("obs_err") == "kp" else 0
        self.obs_dim = observation_dim(j, cfg.get("root_tracking", False), bool(self.obs_err),
                                       cfg.get("uni_aligned", False), self.sensor_only)
        self.ref_skip = cfg.get("pi_ref_skip", False)
        self.clip = clip
        super().__init__(self.obs_dim, self.goal_size, cfg["history_frames"], cfg["z_dim"], j,
                         cfg["policy_hidden"])
        # Keep the original goal encoder. Extend only the decoder input.
        history_dim = (self.obs_dim - self.obs_err)*self.hist + self.obs_err
        self.dec = mlp(cfg["z_dim"] + history_dim + cfg["morphology_dim"] + j, cfg["policy_hidden"], j)
        if self.ref_skip:
            self.register_buffer("ref_q0", torch.zeros(nrobots, j))
            self.register_buffer("ref_alpha", torch.ones(nrobots, j))
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        if cfg.get("robot_specific_normalization", False):
            self.obs_norm = RobotNorm(self.obs_dim, nrobots)
            self.goal_norm = RobotNorm(self.goal_size, nrobots)
        else:
            self.obs_norm = MaskedNorm(self.obs_dim)
            self.goal_norm = MaskedNorm(self.goal_size)
        self.reference_projection = None
        if self.ref_encoder == "xattn":
            # Preserve the initialization stream for the shared Value network.
            with torch.random.fork_rng(devices=[]):
                width = 128
                self.enc = XAttnEncoder(self.obs_dim, self.goal_frame_dim, self.goal_frames, self.hist,
                                        d=width, heads=4)
                if cfg["z_dim"] != width:
                    self.reference_projection = nn.Linear(width, cfg["z_dim"])

    @torch.no_grad()
    def observe(self, obs, goal, mask, robot=0):
        self.obs_norm.update(obs, self.sensor_mask(mask), robot)
        flat, valid = self.goal_features(goal, mask)
        self.goal_norm.update(flat, valid, robot)

    def sensor_mask(self, mask):
        if self.sensor_only:
            return torch.cat((ones(mask, 6), mask, mask, mask), -1)
        return obs_mask(mask, self.obs_dim)

    def goal_features(self, goal, mask):
        if self.sensor_only:
            valid = torch.cat((mask, mask, ones(mask, 6)), -1).unsqueeze(-2).expand_as(goal)
            if self.ref_encoder == "mlp":
                # The MLP reads all joint targets followed by all orientations.
                return tuple(torch.cat((x[..., :-6].flatten(-2), x[..., -6:].flatten(-2)), -1)
                             for x in (goal, valid))
        else:
            valid = goal_mask(mask).unsqueeze(-2).expand_as(goal)
        return goal.flatten(-2), valid.flatten(-2)

    def encode(self, goal, mask, robot=None):
        flat, valid = self.goal_features(goal, mask)
        normalized = self.goal_norm(flat, robot) * valid
        if self.ref_encoder == "xattn":
            # Its attention query depends on the current observation history.
            return normalized
        return torch.tanh(run_mlp(self.enc, normalized))

    @torch.no_grad()
    def set_reference_control(self, robot, spec, slots):
        self.ref_q0[robot].copy_(slots.pack(self.ref_q0.new_tensor(spec.default)))
        scale = slots.pack(self.ref_alpha.new_tensor(spec.scale)).abs()
        self.ref_alpha[robot].copy_(torch.where(slots.mask.bool(), scale, 1.0))

    def reference_action(self, goal, robot):
        if not self.ref_skip:
            return None
        first_q = goal[..., 0, 15:15 + self.ref_q0.shape[-1]]
        return (first_q - self.ref_q0[robot]) / self.ref_alpha[robot]

    def decode(self, obs, z, morph, mask, robot=None, reference=None, *, clip=True):
        history_robot = robot.unsqueeze(-1) if torch.is_tensor(robot) else robot
        x = self.obs_norm(obs, history_robot) * self.sensor_mask(mask).unsqueeze(-2)
        if self.ref_encoder == "xattn":
            if self.reference_projection is None:
                z = run_mlp(lambda h: self.enc(h, z), x)
            else:
                z = torch.tanh(run_mlp(lambda h: self.reference_projection(self.enc(h, z)), x))
        if self.obs_err:
            features = torch.cat((x[..., :-self.obs_err].flatten(-2), x[..., -1, -self.obs_err:]), -1)
        else:
            features = x.flatten(-2)
        action = run_mlp(self.dec, torch.cat((z, features, morph, mask), -1))
        if reference is not None:
            action = action + reference
        if clip:
            action = action.clamp(-self.clip, self.clip)
        return action * mask

    def forward(self, obs_history, goal, morph, mask, robot=None):
        return self.decode(obs_history, self.encode(goal, mask, robot), morph, mask, robot,
                           self.reference_action(goal, robot))


class Discriminator(nn.Module):
    def __init__(self, cfg, morph_dim, no_sync):
        super().__init__()
        hidden = cfg["hidden"]
        self.style_clip = cfg.get("style_logit_clip")
        self.style_max = self.style_clip if self.style_clip is not None else 16.12
        self.norm = SharedNorm(STYLE_DIM)
        self.norm.no_sync = no_sync
        self.encoder = mlp(STYLE_DIM, hidden, 1, act=nn.ReLU)[:-1]
        self.head = nn.Linear(hidden[-1] + morph_dim + len(PHASES), 1)

    def features(self, obs):
        return run_mlp(self.encoder, obs)

    def compute_logits(self, obs, z):
        return self.head(torch.cat((self.features(obs), z), -1)).squeeze(-1)

    def style(self, features, condition):
        # RoboParty/UFO FB-CPR-Aux discriminator log-odds.
        logit = self.compute_logits(self.norm(features), condition).float()
        if self.style_clip is not None:
            return self.style_clip * torch.tanh(logit / self.style_clip)
        p = logit.sigmoid().clamp(1e-7, 1-1e-7)
        return p.log() - (1-p).log()


class Value(uni.Critic):
    def __init__(self, cfg, j, nrobots=1, extra_dim=0, *, immune_input=False):
        root_error_dim = 0 if cfg.get("uni_aligned", False) else 9
        dim = (13 + 2*j + root_error_dim + cfg["goal_frames"]*(15 + 2*j)
               + cfg["morphology_dim"] + j + extra_dim + int(immune_input))
        super().__init__(dim, cfg["value_hidden"])
        normalized_dim = dim - int(immune_input)
        self.norm = (RobotNorm(normalized_dim, nrobots, static=cfg["morphology_dim"]+j)
                     if cfg.get("robot_specific_normalization", False) else MaskedNorm(normalized_dim))
        self.immune_input = immune_input

    @staticmethod
    def features(s, reference, goal, morph, mask, extra=None, extra_mask=None):
        g = goal_mask(mask).unsqueeze(-2).expand_as(goal).flatten(-2)
        features = (invariant_features(s),)
        valid = (ones(mask, 13), mask, mask)
        if reference is not None:
            rp = matvec(yaw_mat(s[1]).transpose(-1, -2), reference[0] - s[0])
            rr = mat_to_6d(matmul(s[1].transpose(-1, -2), reference[1]))
            features += (rp, rr)
            valid += (ones(mask, 9),)
        features += (goal.flatten(-2),)
        valid += (g,)
        if extra is not None:
            features += (extra,)
            valid += (extra_mask,)
        x = torch.cat((*features, morph, mask), -1)
        valid = torch.cat((*valid, ones(mask, morph.shape[-1] + mask.shape[-1])), -1)
        return x, valid

    def forward(self, features, mask, robot=None):
        if self.immune_input:
            normalized = self.norm(features[..., :-1], robot)
            features = torch.cat((normalized, features[..., -1:]), -1)
            return run_mlp(self.net, features * mask).squeeze(-1)
        return run_mlp(self.net, self.norm(features, robot) * mask).squeeze(-1)
