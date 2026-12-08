"""SuperMimic-Reproduced D22 for the packed Roban SEED simulator.

The sampler, lying poses and termination head adapt Mr-Zqr/SuperMimic-Reproduced
01cadfef8cfbb3bff5662a8e3b8b050b6fd0e749 (see THIRD_PARTY_NOTICES.md).
"""

import math

import torch
from torch import nn

from .rotation_math import quat_from_euler_xyz, quat_mul

from .hybrid_sampling import HybridResetSampler


class GetupResetSampler(HybridResetSampler):
    """Public episodic-return sampler, with one-second bins within each clip."""

    def __init__(self, motion, num_envs, max_episode_steps, *, gamma, max_step_reward):
        self.motion = motion
        device = motion.device
        self._init_reset_noise(device)
        bins_per_clip = (motion.clip_len + 49) // 50
        self.clip_bin_offset = bins_per_clip.cumsum(0) - bins_per_clip
        self.bin_count = int(bins_per_clip.sum())
        clip = torch.repeat_interleave(torch.arange(len(bins_per_clip), device=device), bins_per_clip,
                                       output_size=self.bin_count)
        local_bin = torch.arange(self.bin_count, device=device) - self.clip_bin_offset[clip]
        self.bin_start = motion.clip_start[clip] + 50 * local_bin
        self.bin_end = torch.minimum(self.bin_start + 50, motion.clip_end[clip] + 1)
        self.g_max = max_step_reward / (1 - gamma)
        self.bin_return = torch.full((self.bin_count,), self.g_max, device=device)
        self.bin_memory = torch.full_like(self.bin_return, 1 / self.bin_count)
        self.top_probability = self.bin_memory[0]
        shape = (num_envs, max_episode_steps)
        self.rewards = torch.zeros(shape, device=device)
        self.bins = torch.zeros(shape, dtype=torch.int32, device=device)
        self.steps = torch.arange(max_episode_steps, device=device)
        self.gamma_power = gamma ** self.steps.double()

    def sample(self, n, _reset):
        hard = torch.softmax(-25.0 * self.bin_return / self.g_max, dim=0)
        self.bin_memory.lerp_(hard, 0.01)
        p = 0.5 / self.bin_count + 0.4 * hard + 0.1 * self.bin_memory / self.bin_memory.sum()
        self.top_probability = p.max()
        b = torch.multinomial(p, n, replacement=True)
        f = self.bin_start[b] + (torch.rand(n, device=b.device) * (self.bin_end[b] - self.bin_start[b])).long()
        clip = self.motion.clip_id[f]
        return (self.motion.clip_end[clip] - 2).minimum(f).maximum(self.motion.clip_start[clip])

    def observe(self, frames, ep_step, rewards, terminated, truncated, _lying, *, discard):
        clip = self.motion.clip_id[frames]
        bins = self.clip_bin_offset[clip] + (frames - self.motion.clip_start[clip]) // 50
        position = ep_step.long().unsqueeze(-1)
        self.rewards.scatter_(1, position, rewards.unsqueeze(-1))
        self.bins.scatter_(1, position, bins.int().unsqueeze(-1))
        ended = ((terminated | truncated) & ~discard).nonzero().flatten()
        if not ended.numel():
            return
        length = ep_step[ended].long() + 1
        count = int(length.max())
        remaining = length[:, None] - self.steps[:count]
        gamma = self.gamma_power[:count]
        reward = self.rewards[ended, :count].double().masked_fill(remaining <= 0, 0)
        returns = (reward * gamma).flip((1,)).cumsum(1).flip((1,)) / gamma
        # Public trainer leaves bootstrap_fn unset. Ignore the timeout tail.
        clip_end = frames[ended] + 1 >= self.motion.clip_end[clip[ended]]
        timed_out = truncated[ended] & ~clip_end & ~terminated[ended]
        valid = (remaining > 0) & (~timed_out[:, None] | (remaining >= 100))
        used_bins = self.bins[ended, :count][valid].long()
        sums = torch.zeros_like(self.bin_return).index_add_(0, used_bins, returns[valid].float())
        visits = torch.zeros_like(self.bin_return).index_add_(0, used_bins, torch.ones_like(used_bins, dtype=sums.dtype))
        updated = self.bin_return.lerp(sums / visits.clamp_min(1), 0.05)
        self.bin_return.copy_(torch.where(visits > 0, updated, self.bin_return))

    def reset(self, _frames, _mask):
        pass

    def state_dict(self):
        return {name: getattr(self, name).to("cpu", copy=True) for name in ("bin_return", "bin_memory")}

    def load_state_dict(self, state):
        for name in ("bin_return", "bin_memory"):
            getattr(self, name).copy_(state[name])


def lying_start(state, lying, height, pose_probabilities):
    """Reference joint pose, zero velocity, horizontal root orientation with jitter."""
    device = state.device
    n = len(state)
    probs = state.new_tensor(pose_probabilities)
    kind = torch.multinomial(probs, n, replacement=True)
    angle = math.pi / 2
    zero = state.new_zeros(n)
    pitch = torch.where(kind == 0, angle, torch.where(kind == 1, -angle, 0.0))
    side = torch.where(torch.rand(n, device=device) < 0.5, angle, -angle)
    roll = torch.where(kind == 2, side, 0.0)
    q = quat_from_euler_xyz(roll, pitch, zero)
    jitter = state.new_empty((2, n)).uniform_(-0.3, 0.3)
    q = quat_mul(q, quat_from_euler_xyz(jitter[0], jitter[1], zero))
    yaw = quat_from_euler_xyz(zero, zero, state.new_empty(n).uniform_(-math.pi, math.pi))
    state[:, 2] = torch.where(lying, state.new_empty(n).uniform_(*height), state[:, 2])
    state[:, 3:7] = torch.where(lying[:, None], quat_mul(yaw, q), state[:, 3:7])
    state[:, 7:13].masked_fill_(lying[:, None], 0.)
    joints = (state.shape[-1] - 13) // 2
    state[:, 13 + joints:].masked_fill_(lying[:, None], 0.)
    return state


class GetupTerminationHead(nn.Module):
    """Learn a fall probability from normalized height and gravity-Z errors."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64),
                                 nn.SiLU(), nn.Linear(64, 1))

    @torch.no_grad()
    def initialize_from_tracking_thresholds(self):
        # Warm-start near the old analytic logit, (max(|height|, |tilt|) - 1) / 0.05.
        # SiLU(x) - SiLU(-x) = x. Scaled SiLU approximates the rectifier in max(a, b) = b + relu(a-b).
        scale = 64.
        first, second, last = self.net[0], self.net[2], self.net[4]
        first.weight[:3].zero_()
        first.bias[:3].zero_()
        first.weight[0, 2] = scale
        first.weight[0, 3] = -scale
        first.weight[1, 3] = scale
        first.weight[2, 3] = -scale
        second.weight[:2].zero_()
        second.bias[:2].zero_()
        second.weight[0, :3] = second.weight.new_tensor((1., 1., -1.))
        second.weight[1, :3] = -second.weight[0, :3]
        last.weight.zero_()
        last.weight[0, :2] = last.weight.new_tensor((20. / scale, -20. / scale))
        last.bias.fill_(-20.)

    def forward(self, state, reference):
        height = (reference[0][..., 2] - state[0][..., 2]) / 0.25
        tilt = (state[1][..., 2, 2] - reference[1][..., 2, 2]) / 0.8
        x = torch.stack((height, tilt), -1)
        return self.net(torch.cat((x, x.abs()), -1)).squeeze(-1)
