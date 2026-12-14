"""Bounded discounted returns for shared Actor and Value training."""

import torch


def discounted_cap(steps, gamma, reward_max):
    if gamma == 1:
        return steps * reward_max
    return reward_max * (1 - gamma ** steps) / (1 - gamma)


def actor_return(rewards, done, bootstrap, gamma):
    survival = torch.cumprod(1 - done, dim=0)
    active = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), dim=0)
    discount = gamma ** torch.arange(len(rewards), device=rewards.device, dtype=rewards.dtype)
    tail = gamma ** len(rewards) * survival[-1] * bootstrap
    return (rewards * active * discount[:, None]).sum(0) + tail, survival, active


def lambda_returns(rewards, done, values, gamma, lam, caps=None):
    target = values[-1]
    targets = []
    for k in range(len(rewards) - 1, -1, -1):
        target = rewards[k] + gamma * (1 - done[k]) * ((1 - lam) * values[k + 1] + lam * target)
        if caps is not None:
            target = target.minimum(caps[k])
        targets.append(target)
    return torch.stack(targets[::-1])


def party_value_targets(rewards, done, values, gamma, lam, clip, raw):
    """With raw Value, clamp the completed lambda targets after recursion."""
    next_values = values if raw else values.clamp(-clip, clip)
    targets = lambda_returns(rewards, done, next_values, gamma, lam)
    return targets.clamp(-clip, clip) if raw else targets
