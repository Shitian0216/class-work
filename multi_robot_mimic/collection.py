"""Native-DoF exploration and observation-statistics adapters.

ActionExploration source: lzyang2000/morphmimic, commit 770394b4a0cad9effbf807a6c03435d1699733d0,
src/morphmimic/train/collector.py, Collector.set_exploration / step.
The upstream defaults are det_frac=0 and clean_action_record=False.
"""
import math

import torch


def collection_settings(training):
    defaults = dict(action_noise=0.1, observation_noise=True,
                    observation_noise_profile="uni", collect_det_frac=0.0,
                    clean_action_record=False, observation_normalization="clean")
    return {key: training.get(key, value) for key, value in defaults.items()}


@torch.no_grad()
def include_additive_observation_variance(policy, bodies):
    """Adapt old clean-input statistics on a switch to additive uniform noise.

    Local checkpoint migration, not an upstream training step. For independent
    U[-h, h] noise, the mean is unchanged and variance gains h**2/3. Keeping
    counts also works for already-frozen statistics. A fresh run needs no migration.
    """
    variances = [body.slots.observation(body.mdp.obs_noise).square()/3 for body in bodies]
    norm = policy.obs_norm
    if hasattr(norm, "bodies"):
        if len(norm.bodies) != len(variances):
            raise ValueError("Observation statistics and robot order disagree")
        for stats, variance in zip(norm.bodies, variances, strict=True):
            stats.var.add_(variance)
    else:
        # Each valid semantic slot has the same official half-width across robots.
        norm.var.add_(torch.stack(variances).amax(0))


class ActionExploration:
    def __init__(self, num_envs, device, noise_std=0.1, det_frac=0.0, clean_action_record=False):
        if not 0 <= det_frac <= 1 or not math.isfinite(noise_std) or noise_std < 0:
            raise ValueError("Expected det_frac in [0, 1] and finite, nonnegative action noise")
        self.num_deterministic = round(det_frac * num_envs)
        self.noise_scale = (torch.arange(num_envs, device=device) >= self.num_deterministic).float()[:, None]
        self.noise_std, self.clean_action_record = noise_std, clean_action_record

    def __call__(self, action):
        executed = action + torch.randn_like(action) * (self.noise_std * self.noise_scale)
        # Physics / dynamics replay use executed; the observation and action-rate
        # penalty use the clean policy command when clean_action_record is enabled.
        return executed, action if self.clean_action_record else None
