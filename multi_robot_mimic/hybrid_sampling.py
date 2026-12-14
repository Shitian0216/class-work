"""Use SuperMimic's return-based resets with our packed SEED motions."""
import torch
import torch.distributed as dist

from .return_sampler import ReturnSampler, ReturnSamplerCfg
from .rotation_math import quat_from_euler_xyz, quat_mul


def sum_bin_statistics(count, total):
    statistics = torch.stack((count, total))
    dist.all_reduce(statistics)
    return statistics.unbind()


class HybridResetSampler:
    def __init__(self, motion, num_envs, step_dt, max_step_reward, *, workers):
        self.motion = motion
        self.bin_count = int(motion.num_frames // (0.2 / step_dt)) + 1
        if int(motion.clip_len.min()) < 2:
            raise ValueError("SuperMimic requires at least two frames per clip")
        self.sampler = ReturnSampler(
            ReturnSamplerCfg(), self.bin_count, motion.num_frames, num_envs, max_step_reward,
            motion.device, reduce_statistics=sum_bin_statistics if workers > 1 else None,
        )
        self._pending = None
        self._set_probabilities(torch.full((self.bin_count,), 1 / self.bin_count, device=motion.device))
        self._init_reset_noise(motion.device)

    def _init_reset_noise(self, device):
        # MJLab flat-tracking reference-state reset perturbations, in native joint order.
        self.pose_width = torch.tensor((0.05, 0.05, 0.01, 0.1, 0.1, 0.2), device=device)
        self.velocity_width = torch.tensor((0.5, 0.5, 0.2, 0.52, 0.52, 0.78), device=device)

    def _set_probabilities(self, probabilities):
        self.cdf = probabilities.cumsum(0, dtype=torch.float64)
        self.top_probability = probabilities.max()

    def sample(self, n, _reset):
        # With-replacement sampling from the same PMF as MJLab. Cache the CDF
        # because the full library has millions of bins but changes every 20 steps.
        draw = torch.rand(n, dtype=torch.float64, device=self.motion.device) * self.cdf[-1]
        bins = torch.searchsorted(self.cdf, draw, right=True).clamp_max_(self.bin_count - 1)
        total = self.motion.num_frames - 1
        lo = bins * total // self.bin_count
        hi = (bins + 1) * total // self.bin_count
        frames = lo + (torch.rand(n, device=self.motion.device) * (hi - lo)).long()
        last = self.motion.clip_end[self.motion.clip_id[frames]]
        return torch.where(frames == last, frames - 1, frames)

    def reset_state(self, state, lower, upper):
        pose = (2 * torch.rand_like(state[..., :6]) - 1) * self.pose_width
        velocity = (2 * torch.rand_like(state[..., 7:13]) - 1) * self.velocity_width
        state[..., :3] += pose[..., :3]
        rotation = quat_from_euler_xyz(*pose[..., 3:].unbind(-1))
        state[..., 3:7] = quat_mul(rotation, state[..., 3:7])
        state[..., 7:13] += velocity
        joints = state[..., 13:13 + lower.numel()]
        joints.copy_((joints + (2 * torch.rand_like(joints) - 1) * 0.1).clamp(lower, upper))
        return state

    def observe(self, frames, _ep, rewards, terminated, truncated, _lying):
        clip_end = frames + 1 >= self.motion.clip_end[self.motion.clip_id[frames]]
        # Upstream counts simultaneous termination and truncation as truncation.
        self._pending = self.sampler.record(
            frames, rewards, terminated & ~truncated, clip_end, truncated & ~clip_end,
        )

    def reset(self, _frames, _mask):
        # The real simulator resets with the previous distribution before the
        # runner publishes the newly measured weights, including on empty resets.
        if self._pending is not None:
            self._set_probabilities(self._pending)
            self._pending = None

    def report(self):
        return {"bins": self.bin_count, "max_probability_over_uniform": float(self.top_probability) * self.bin_count}

    def state_dict(self):
        return {name: getattr(self.sampler, name).to("cpu", copy=True) for name in ("value", "count", "effort")}

    def load_state_dict(self, state):
        for name in ("value", "count", "effort"):
            getattr(self.sampler, name).copy_(state[name])
        self._set_probabilities(self.sampler.distribution())
