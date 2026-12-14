"""Stubborn v2 (§III and Appendix A) on the native SEED/MuJoCo interface."""
import math

import numpy as np
import torch
import torch.distributed as dist

from .geometry import matvec

from .hybrid_sampling import HybridResetSampler
from .hybrid_score import MotionTrackingScore


def heading_inverse(rotation):
    x, y = rotation[..., 0, 0], rotation[..., 1, 0]
    # Use the lateral axis if the forward axis is effectively vertical.
    regular = x.square() + y.square() > 1e-6
    x = torch.where(regular, x, rotation[..., 1, 1])
    y = torch.where(regular, y, -rotation[..., 0, 1])
    length = (x.square() + y.square()).clamp_min(1e-6).sqrt()
    c, s = x / length, y / length
    zero, one = torch.zeros_like(c), torch.ones_like(c)
    return torch.stack((c, s, zero, -s, c, zero, zero, zero, one), -1).unflatten(-1, (3, 3))


class StubbornScore(MotionTrackingScore):
    # Table V's positive tracking terms. Compare PPO and imagination with
    # identical rewards on state and action. Contact force is not in W's state.
    max_step_reward = 3.5 * MotionTrackingScore.dt

    def __init__(self, spec, motion, device, *, stubborn, **observation):
        super().__init__(spec, motion, device, **observation)
        self.settings = stubborn
        self.angle_cos = math.cos(stubborn["orientation_threshold_rad"])

    def bad_tracking(self, state, reference):
        height = (state[0][..., 2] - reference[0][..., 2]).abs()
        cosine = ((state[1] * reference[1]).sum((-1, -2)) - 1) * 0.5
        return (height > self.settings["height_threshold_m"]) | (cosine < self.angle_cos)

    def aligned_links(self, state, body):
        p, _, v, w = self.tracked_bodies(body)
        heading = heading_inverse(state[1]).unsqueeze(-3)
        return matvec(heading, p - state[0].unsqueeze(-2)), matvec(heading, v), matvec(heading, w)

    def reward_and_error(self, state, frames, action, previous_action):
        reference = self.motion.ref_state(frames)
        p, v, w = self.aligned_links(state, self.kin.forward(*state))
        rp, rv, rw = self.aligned_links(reference, self.motion.body_state(frames))
        position = (p - rp).square().sum(-1)
        joint_pos = (state[4] - reference[4]).square().sum(-1)
        joint_vel = (state[5] - reference[5]).square().sum(-1)
        linear = (v - rv).square().sum(-1).mean(-1)
        angular = (w - rw).square().sum(-1).mean(-1)
        reward = ((-joint_pos / 0.1).exp() + 0.5 * (-joint_vel / 5.0).exp()
                  + 0.5 * (-linear / 0.25).exp() + 0.5 * (-angular / 0.5).exp()
                  + (-position.mean(-1) / 0.01).exp())
        action_rate = (action - previous_action).square().sum(-1)
        return self.dt * (reward - 0.01 * action_rate), position.sqrt().mean(-1), self.bad_tracking(state, reference)

    def reward(self, state, frames, action, previous_action, terms=False, *, imagined=False):
        reward, keypoint_error, bad = self.reward_and_error(state, frames, action, previous_action)
        return (reward, {"keypoint_error": keypoint_error, "bad_tracking": bad}) if terms else reward

    def termination(self, state, frames):
        return self.bad_tracking(state, self.motion.ref_state(frames)) & (
            torch.rand_like(state[0][..., 2]) < self.settings["termination_probability"]
        )

    def soft_termination(self, state, frames):
        # Marginalize Bernoulli termination for the expected discounted return.
        # Real episode boundaries still come from sampled events.
        return self.bad_tracking(state, self.motion.ref_state(frames)).float() * self.settings["termination_probability"]


class StubbornResetSampler(HybridResetSampler):
    """Eq. 4–6 updates on individual frames or bins weighted by frame overlap."""

    def __init__(self, motion, num_envs, settings, *, workers):
        self.motion, self.settings, self.workers = motion, settings, workers
        self.width = settings["bin_frames"]
        self.bin_count = (motion.num_frames + self.width - 1) // self.width
        self.weights = torch.ones(self.bin_count, device=motion.device)
        self.delta = torch.zeros(self.bin_count + 1, device=motion.device)
        self.segment_start = torch.zeros(num_envs, dtype=torch.long, device=motion.device)
        self.error_sum = torch.zeros(num_envs, device=motion.device)
        self.ticks = 0
        self.refresh_cdf()
        # Reuse the reference-state reset perturbations of our 76k baseline.
        self.pose_width = torch.tensor((0.05, 0.05, 0.01, 0.1, 0.1, 0.2), device=motion.device)
        self.velocity_width = torch.tensor((0.5, 0.5, 0.2, 0.52, 0.52, 0.78), device=motion.device)

    def refresh_cdf(self):
        self.cdf = self.weights.cumsum(0, dtype=torch.float64)
        self.top_probability = self.weights.max() / self.cdf[-1]

    def sample(self, n, _reset):
        draw = torch.rand(n, dtype=torch.float64, device=self.motion.device) * self.cdf[-1]
        bins = torch.searchsorted(self.cdf, draw, right=True).clamp_max_(self.bin_count - 1)
        start = bins * self.width
        length = (self.motion.num_frames - start).clamp_max(self.width)
        return start + (torch.rand(n, device=self.motion.device) * length).long()

    def reset(self, frames, mask):
        self.segment_start.copy_(torch.where(mask, frames, self.segment_start))
        self.error_sum.masked_fill_(mask, 0)

    def add_bins(self, start, stop, amount):
        self.delta.scatter_add_(0, start, amount)
        self.delta.scatter_add_(0, stop, -amount)

    def add_interval(self, start, stop, amount):
        """Add an episode's increment in proportion to each bin's covered frames."""
        width = self.width
        first = (start // width).clamp_max(self.bin_count - 1)
        last = ((stop - 1) // width).clamp(min=0, max=self.bin_count - 1)
        left = ((first + 1) * width).minimum(stop) - start
        self.add_bins(first, first + 1, amount * left.clamp_min(0) / width)
        right = (stop - last * width) * (last > first)
        self.add_bins(last, last + 1, amount * right / width)
        interior_stop = last.maximum(first + 1)
        self.add_bins(first + 1, interior_stop, amount)

    def observe(self, frames, ep_step, error, terminated, truncated, _lying):
        self.error_sum.add_(error)
        start = self.segment_start
        length = ep_step.long() + 1
        end = frames + 1
        half = (start + length // 2).minimum(end)
        third = (start + length // 3).minimum(end)
        two_thirds = (start + 2 * length // 3).minimum(end)
        ended = terminated | truncated
        hard = ended & (self.error_sum >= self.settings["success_error_m"] * length)
        good_timeout = ended & ~hard & truncated
        good_terminated = ended & ~hard & ~truncated
        up, down = self.settings["weight_increase"], self.settings["weight_decrease"]
        self.add_interval(start, end, up * hard)
        self.add_interval(start, half, -2 * down * good_timeout)
        self.add_interval(half, end, -down * good_timeout)
        self.add_interval(start, third, -2 * down * good_terminated)
        self.add_interval(third, half, -down * good_terminated)
        self.add_interval(two_thirds, end, up * good_terminated)
        self.ticks += 1
        if self.ticks == self.settings["sampler_refresh_steps"]:
            self.flush()

    def flush(self):
        if self.ticks == 0:
            return
        if self.workers > 1:
            dist.all_reduce(self.delta)
        self.weights.add_(self.delta[:-1].cumsum(0)).clamp_(0.05, 1.0)
        self.delta.zero_()
        self.ticks = 0
        self.refresh_cdf()

    def state_dict(self):
        return {"weights": self.weights.cpu()}

    def load_state_dict(self, state):
        self.weights.copy_(state["weights"])
        self.refresh_cdf()


class EpisodeStubbornResetSampler(StubbornResetSampler):
    """Update and draw after each completed episode using per-frame weights."""

    block_size = 512

    def __init__(self, motion, num_envs, settings, *, seed):
        self.motion, self.settings = motion, settings
        self.weights = np.ones(motion.num_frames, dtype=np.float32)
        self.segment_start = torch.zeros(num_envs, dtype=torch.long, device=motion.device)
        self.error_sum = torch.zeros(num_envs, device=motion.device)
        self.pose_width = torch.tensor((0.05, 0.05, 0.01, 0.1, 0.1, 0.2), device=motion.device)
        self.velocity_width = torch.tensor((0.5, 0.5, 0.2, 0.52, 0.52, 0.78), device=motion.device)
        self.rng = np.random.default_rng(seed)
        self.pending_frames = None
        self.build_index()

    def build_index(self):
        starts = np.arange(0, len(self.weights), self.block_size)
        sums = np.add.reduceat(self.weights, starts, dtype=np.float64)
        prefix = np.r_[0., sums.cumsum()]
        indexes = np.arange(1, len(prefix))
        # Fenwick tree of block masses. Sampling still uses individual frame weights.
        self.tree = np.r_[0., prefix[indexes] - prefix[indexes - (indexes & -indexes)]]
        self.total = float(prefix[-1])
        self.first_bit = 1 << (len(sums).bit_length() - 1)

    def draw_frame(self):
        ticket = self.rng.random() * self.total
        index, bit = 0, self.first_bit
        while bit:
            candidate = index + bit
            if candidate < len(self.tree) and self.tree[candidate] <= ticket:
                ticket -= self.tree[candidate]
                index = candidate
            bit >>= 1
        start = index * self.block_size
        cumulative = self.weights[start:start + self.block_size].cumsum(dtype=np.float64)
        return start + min(int(np.searchsorted(cumulative, ticket, side="right")), len(cumulative) - 1)

    def change_weights(self, start, stop, change):
        while start < stop:
            block = start // self.block_size + 1
            right = min(stop, block * self.block_size)
            values = self.weights[start:right]
            before = values.sum(dtype=np.float64)
            np.clip(values + change, 0.05, 1.0, out=values)
            delta = values.sum(dtype=np.float64) - before
            self.total += delta
            while block < len(self.tree):
                self.tree[block] += delta
                block += block & -block
            start = right

    def finish_episode(self, start, stop, length, error_sum, timed_out):
        up, down = self.settings["weight_increase"], self.settings["weight_decrease"]
        if error_sum >= length * self.settings["success_error_m"]:
            self.change_weights(start, stop, up)
        elif timed_out:
            half = min(stop, start + length // 2)
            self.change_weights(start, half, -2 * down)
            self.change_weights(half, stop, -down)
        else:
            third = min(stop, start + length // 3)
            half = min(stop, start + length // 2)
            last_third = min(stop, start + 2 * length // 3)
            self.change_weights(start, third, -2 * down)
            self.change_weights(third, half, -down)
            self.change_weights(last_third, stop, up)
        return self.draw_frame()

    def observe(self, frames, ep_step, error, terminated, truncated, _lying, *, discard=None):
        self.error_sum.add_(error if discard is None else error.masked_fill(discard, 0.))
        ended = (terminated | truncated).nonzero().flatten()
        self.pending_frames = self.segment_start
        if ended.numel():
            discarded = torch.zeros_like(truncated) if discard is None else discard
            stats = torch.stack((self.segment_start[ended].double(), frames[ended] + 1, ep_step[ended] + 1,
                                 self.error_sum[ended], truncated[ended], discarded[ended]), dim=-1).cpu().tolist()
            # Ties within one control step follow the environment index order.
            drawn = [self.draw_frame() if rejected else
                     self.finish_episode(int(start), int(stop), int(length), error_sum, timeout)
                     for start, stop, length, error_sum, timeout, rejected in stats]
            self.pending_frames = self.segment_start.clone()
            self.pending_frames[ended] = torch.tensor(drawn, dtype=torch.long, device=self.motion.device)

    def sample(self, n, _reset):
        if self.pending_frames is not None:
            frames, self.pending_frames = self.pending_frames, None
            return frames
        return torch.tensor([self.draw_frame() for _ in range(n)], dtype=torch.long, device=self.motion.device)

    def flush(self):
        # Episode updates are already reflected in both the weights and index.
        pass

    def report(self):
        return dict(bins=len(self.weights),
                    max_probability_over_uniform=float(self.weights.max()) * len(self.weights) / self.total)

    def state_dict(self):
        return dict(weights=torch.from_numpy(self.weights), rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        np.copyto(self.weights, state["weights"].cpu().numpy())
        self.rng.bit_generator.state = state["rng"]
        self.build_index()
