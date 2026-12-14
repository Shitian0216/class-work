"""PartyMimic's mirror, self-imitation and Value-gradient targets for shared training."""

from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from .geometry import flatten_state, unflatten_state

from .mirror import Mirror
from .imagination_objective import actor_objective


def make_mirror(spec, device, payload):
    names = [name + "_joint" for name in spec.semantic]
    counterpart = [name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
                   for name in names]
    perm = [names.index(name) for name in counterpart]
    data = mujoco.MjData(spec.model)
    mujoco.mj_kinematics(spec.model, data)
    axes = data.xaxis[1:]
    pairing = (axes * axes[perm] * np.array([-1., 1., -1.])).sum(1)
    if (np.abs(pairing) < 0.95).any():
        raise ValueError(f"{spec.id}: incompatible axes for left/right world-model mirroring")
    joint_end = 1 + spec.J
    slices = {"joint_offset": slice(1, joint_end), "com": slice(joint_end, joint_end + 3)}
    if payload:
        slices["payload"] = slice(joint_end + 3, joint_end + 5)
    return Mirror(SimpleNamespace(joint_names=names, mirror_sign=np.sign(pairing).tolist()), slices, device)


def mirror_windows(rows, n, mirror):
    if n:
        for key in ("s", "s1"):
            rows[key][:n] = flatten_state(mirror.state(unflatten_state(rows[key][:n])))
        for key in ("a", "a_prev"):
            rows[key][:n] = mirror.joints(rows[key][:n])
        rows["xi"][:n] = mirror.xi(rows["xi"][:n])
    return rows


def select(s, index):
    return tuple(x[index] for x in s)


@torch.no_grad()
def imitation_weight(body, start, horizon, gamma, contact_reward, v0, evaluate_end, cap):
    rows, recorded = body.replay.forward_from(start, horizon)
    frames = rows["f"]
    f1 = (frames + 1).minimum(body.motion.clip_end[body.motion.clip_id[frames]])
    states = unflatten_state(rows["s1"])
    reward = body.mdp.reward(states, f1, rows["a"], rows["a_prev"], w_contact=contact_reward)
    done = (rows["terminated"] | rows["truncated"]).float()
    tail = evaluate_end(select(states, -1), f1[-1])
    actual, _, _ = actor_objective(reward, done, tail, gamma)
    advantage = (actual - v0) * recorded
    weight = (advantage / (advantage.abs().mean() + 1e-6)).clamp(0, cap)
    fraction = (advantage > 0).sum() / recorded.sum().clamp_min(1)
    return weight, fraction


def _rot_vee(matrix):
    return torch.stack((matrix[..., 2, 1] - matrix[..., 1, 2], matrix[..., 0, 2] - matrix[..., 2, 0],
                        matrix[..., 1, 0] - matrix[..., 0, 1]), -1)


def _grad_coords(gradient, rotation, scale):
    rot = _rot_vee(rotation.transpose(-1, -2) @ gradient[1])
    return torch.cat((gradient[0], rot, *gradient[2:]), -1) * scale


def value_gradient_target(body, state, retained, action, frames, reward, done, continuation, bootstrap,
                          gamma, actor_scale, contact_reward):
    """Recover dG/dS from the BPTT gradient after removing the incoming step's terms."""
    h = reward.shape[0]
    with torch.no_grad():
        g, returns = bootstrap.detach(), []
        for t in range(h - 1, 0, -1):
            g = reward[t].detach() + gamma * (1 - done[t].detach()) * g
            returns.append(g)
        g = torch.stack(returns[::-1])
        ct = continuation.detach()
        disc = gamma ** torch.arange(h, device=reward.device, dtype=torch.float32)[:, None]
        coeff = disc * ct
        states = select(state, slice(1, -1))
        delta_rot = 0.5 * _rot_vee(state[1][:-1].transpose(-1, -2) @ state[1][1:])
        delta = (state[0][1:] - state[0][:-1], delta_rot, *(s[1:] - s[:-1] for s in state[2:]))
        scale = torch.cat(delta, -1).flatten(0, 1).std(0).clamp_min(1e-6)
    leaf = tuple(s.detach().requires_grad_() for s in states)
    real = body.slots.native_state(leaf)
    local_reward = body.mdp.reward(real, frames[1:-1], action[1:-1].detach(), action[:-2].detach(),
                                   w_contact=contact_reward)
    local_done = body.mdp.soft_termination(real, frames[1:-1])
    incoming = (coeff[:-1] * (local_reward - gamma * g * local_done)).sum()
    local = torch.autograd.grad(incoming, leaf, allow_unused=True)
    targets = []
    for observed, direct, s in zip(retained, local, states, strict=True):
        denom = coeff[1:].clamp_min(1e-3).reshape(*coeff[1:].shape, *([1] * (s.ndim - 2)))
        target = (-actor_scale * observed - (direct if direct is not None else 0.0)) / denom
        targets.append(target.flatten(0, 1).detach())
    return tuple(targets), (ct[1:] > 0.5).flatten(), scale.detach()


def gradient_consistency(value, features, state, target, valid, scale):
    """PartyMimic's relative gradient loss with a finite-difference feature Jacobian."""
    state = tuple(x.detach().requires_grad_() for x in state)
    x, mask = features(state)
    leaf = x.detach().requires_grad_()
    u = torch.autograd.grad(value(leaf, mask).sum(), leaf, create_graph=True)[0]
    grad = torch.autograd.grad(x, state, grad_outputs=u.detach(), allow_unused=True)
    grad = tuple((g if g is not None else torch.zeros_like(s)).detach().requires_grad_()
                 for g, s in zip(grad, state, strict=True))
    rotation = state[1].detach()
    zt = _grad_coords(target, rotation, scale)
    zg = _grad_coords(grad, rotation, scale)
    count = valid.sum().clamp_min(1)
    denom = (valid * zt.square().sum(-1)).sum() / count
    error = (valid * (zg - zt).square().sum(-1)).sum() / count / denom.clamp_min(1e-12)
    direction = torch.autograd.grad(error, grad)
    with torch.no_grad():
        eps = 0.05 / _grad_coords(direction, rotation, 1 / scale).norm(dim=-1).clamp_min(1e-12)
        delta = tuple(eps.reshape(len(eps), *([1] * (s.ndim - 1))) * d
                      for d, s in zip(direction, state, strict=True))
        plus = features(tuple(s + d for s, d in zip(state, delta, strict=True)))[0]
        minus = features(tuple(s - d for s, d in zip(state, delta, strict=True)))[0]
        jac = (plus - minus) / (2 * eps[:, None])
        cosine = ((zg * zt).sum(-1) / (zg.norm(dim=-1) * zt.norm(dim=-1)).clamp_min(1e-12) * valid)
    return (u * jac).sum(), error.detach(), cosine.sum() / count
