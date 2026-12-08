"""Return-based reset sampling for each robot's SEED references."""

import torch

from .geometry import mat_to_quat, quat_to_mat, so3_exp


BIN_FRAMES = 50
FAIL_RESET_SHARE = 0.30


def _bin_ema_w(stat, bins, values, weight, old):
    # PartyMimic env.py averages simultaneous episode ends before the EMA.
    sums = torch.zeros_like(stat).index_add_(0, bins, torch.where(weight > 0, values, 0.0))
    count = torch.zeros_like(stat).index_add_(0, bins, weight)
    return torch.where(count > 0, old * stat + (1 - old) * sums / count.clamp_min(1), stat)


class MotionResetSampler:
    """Score one-second bins using real rollouts, independently for each robot."""

    def __init__(self, motion, envs, gamma, step_reward_max, include_ground, *,
                 prioritize_returns=True, fail_reset=FAIL_RESET_SHARE, terminal_bins=False):
        self.motion = motion
        self.gamma = gamma
        self.max_return = step_reward_max / (1 - gamma)
        self.prioritize_returns = prioritize_returns
        self.fail_reset = fail_reset
        device = motion.device
        count = motion.training_clip_count
        available_frames = motion.clip_len[:count] if terminal_bins else motion.clip_len[:count] - 1
        bins_per_clip = (available_frames + BIN_FRAMES - 1) // BIN_FRAMES
        first_bin = bins_per_clip.cumsum(0) - bins_per_clip
        clip = torch.repeat_interleave(torch.arange(count, device=device), bins_per_clip)
        self.bin_clip = clip
        bins = torch.arange(len(clip), device=device)
        self.bin_start = motion.clip_start[clip] + (bins - first_bin[clip]) * BIN_FRAMES
        end = (self.bin_start + BIN_FRAMES).minimum(motion.clip_end[clip])
        self.frames = None if include_ground else motion.normal_frames
        if self.frames is None:
            self.start, self.end = self.bin_start, end
        else:
            self.start = torch.searchsorted(self.frames, self.bin_start)
            self.end = torch.searchsorted(self.frames, end)
        self.valid = self.end >= self.start if terminal_bins else self.end > self.start
        eligible_bins = self.valid.nonzero().flatten()
        if not len(eligible_bins):
            raise ValueError("No legal training reset frames for PartyMimic sampling")
        self.eligible_count = len(eligible_bins)
        previous = (bins - 1).clamp_min(0)
        self.previous_bin = torch.where((clip[previous] == clip) & self.valid[previous], previous, bins)
        self.floor = self._diversity_floor(eligible_bins, end)
        uniform = self.valid.float() / self.eligible_count
        self.stats = torch.stack((torch.zeros_like(uniform), torch.zeros_like(uniform), uniform))
        self.bin_return, self.bin_failure, self.bin_weight = self.stats.unbind()
        self.start_bin = torch.zeros(envs, dtype=torch.long, device=device)
        self.episode_discounted = torch.zeros(envs, device=device)
        self.episode_reward = torch.zeros_like(self.episode_discounted)

    def _diversity_floor(self, bins, end):
        # PartyMimic motion.py uses five reference features and 24 k-means clusters.
        # Gather small blocks from the loaded shard to avoid a full FP32 frame cache.
        steps = torch.arange(BIN_FRAMES, device=bins.device)
        joint_vel = 13 + self.motion.kin.q_lo.numel()
        features = []
        for part in bins.split(512):
            frame = self.bin_start[part, None] + steps
            valid = frame < end[part, None]
            state = self.motion.packed_state(frame.minimum(end[part, None] - 1))
            height = state[..., 2]
            stats = torch.stack((height, height.square(), state[..., 7:9].norm(dim=-1),
                                 state[..., 12].abs(), state[..., joint_vel:].norm(dim=-1)), -1)
            av = (stats * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
            z, z2, speed, yaw_rate, joint_speed = av.unbind(1)
            features.append(torch.stack((z, (z2 - z.square()).clamp_min(0).sqrt(),
                                         speed.log1p(), yaw_rate, joint_speed.log1p()), 1))
        x = torch.cat(features)
        x = (x - x.mean(0)) / x.std(0, correction=0).clamp_min(1e-6)
        clusters = min(24, len(x))
        rng = torch.Generator().manual_seed(0)
        centers = x[torch.randperm(len(x), generator=rng)[:clusters].to(x.device)]
        ones = x.new_ones(len(x))
        for _ in range(50):
            labels = torch.cdist(x, centers).argmin(1)
            counts = x.new_zeros(clusters).index_add_(0, labels, ones)
            totals = torch.zeros_like(centers).index_add_(0, labels, x)
            centers = torch.where(counts[:, None] > 0, totals / counts[:, None].clamp_min(1), centers)
        labels = torch.cdist(x, centers).argmin(1)
        counts = x.new_zeros(clusters).index_add_(0, labels, ones)
        floor = x.new_zeros(len(self.bin_start))
        floor[bins] = 1 / ((counts > 0).sum() * counts[labels])
        return floor

    def probabilities(self, reset=None):
        priority = (-25 * self.bin_return / self.max_return).masked_fill(~self.valid, -torch.inf).softmax(0)
        history = self.bin_weight.masked_fill(~self.valid, 0)
        if reset is not None:
            history = torch.where(reset, 0.999 * history + 0.001 * priority, history)
            self.bin_weight.copy_(history)
        total_weight = history.sum()
        history = torch.where(total_weight > 0, history / total_weight.clamp_min(1e-6), self.floor)
        return self.mix_failures(0.5 * self.floor + 0.4 * priority + 0.1 * history)

    def mix_failures(self, probs):
        if not self.fail_reset:
            return probs
        failures = torch.zeros_like(self.bin_failure).index_add_(0, self.previous_bin, self.bin_failure)
        failures.masked_fill_(~self.valid, 0)
        total = failures.sum()
        fail_prob = torch.where(total > 0, failures / total.clamp_min(1e-6), probs)
        return (1 - self.fail_reset) * probs + self.fail_reset * fail_prob

    def sample(self, n, reset):
        bins = torch.multinomial(self.probabilities(reset), n, replacement=True)
        start = self.start[bins]
        positions = start + (torch.rand(n, device=bins.device) * (self.end[bins] - start)).long()
        return positions if self.frames is None else self.frames[positions]

    def frame_bins(self, frames):
        return (torch.searchsorted(self.bin_start, frames, right=True) - 1).clamp_min(0)

    def reset(self, frames, mask):
        if not self.prioritize_returns:
            return
        self.start_bin.copy_(torch.where(mask, self.frame_bins(frames), self.start_bin))
        self.episode_discounted.masked_fill_(mask, 0)
        self.episode_reward.masked_fill_(mask, 0)

    def observe(self, frames, ep_step, reward, terminated, truncated, lying):
        failure_bin = self.frame_bins(frames)
        if not (self.prioritize_returns or self.fail_reset):
            return failure_bin
        # Supplemental get-up references use the separate lying-reset schedule.
        clip = self.motion.clip_id[frames]
        tracked = ~lying & (clip < self.motion.training_clip_count) & (self.motion.clip_len[clip] > 1)
        done = (terminated | truncated) & tracked
        weight = done.float()
        if self.prioritize_returns:
            self.episode_discounted.add_(self.gamma ** ep_step.float() * reward)
            self.episode_reward.add_(reward)
            steps = ep_step.float() + 1
            bootstrap = self.gamma ** steps * (self.episode_reward / steps) / (1 - self.gamma)
            returns = self.episode_discounted + torch.where(terminated, 0.0, bootstrap)
            self.bin_return.copy_(_bin_ema_w(self.bin_return, self.start_bin, returns, weight, 0.8))
        if self.fail_reset:
            past = torch.where(done.any(), self.bin_failure * 0.999, self.bin_failure)
            self.bin_failure.copy_(_bin_ema_w(past, failure_bin, terminated.float(), weight, 0.9))
        return failure_bin

    def report(self):
        return {
            "bins": self.eligible_count,
            "max_probability_over_uniform": float(self.probabilities().max()) * self.eligible_count,
        }


class UniResetSampler(MotionResetSampler):
    """Uni-SuperMimic's one-second return sampling and reference pose resets."""

    def __init__(self, motion, envs, gamma, step_reward_max):
        super().__init__(motion, envs, gamma, step_reward_max, include_ground=True, fail_reset=0.0,
                         terminal_bins=True)
        self.reset_width = torch.tensor(
            [0.05, 0.05, 0.01, 0.1, 0.1, 0.2, 0.5, 0.5, 0.2, 0.52, 0.52, 0.78],
            device=motion.device,
        )

    def _diversity_floor(self, _bins, _end):
        # Uni distributes the uniform component equally across one-second bins.
        return self.valid.float() / self.eligible_count

    def reset_state(self, state, lower, upper):
        noise = (2 * torch.rand_like(state[..., :12]) - 1) * self.reset_width
        position = state[..., :3] + noise[..., :3]
        rotation = mat_to_quat(so3_exp(noise[..., 3:6]) @ quat_to_mat(state[..., 3:7]))
        velocity = state[..., 7:13] + noise[..., 6:]
        joints, joint_velocity = state[..., 13:].chunk(2, -1)
        joints = (joints + (2 * torch.rand_like(joints) - 1) * 0.1).clamp(lower, upper)
        return torch.cat((position, rotation, velocity, joints, joint_velocity), -1)
