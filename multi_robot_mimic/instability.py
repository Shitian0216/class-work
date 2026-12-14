"""Extra world-model supervision for post-push and off-balance motion."""

import torch
from torch.nn import functional as F


def recovery_window(state, reference, after_push):
    """Select recovery samples relative to the commanded pose and motion."""
    position, rotation, velocity = state[:3]
    ref_position, ref_rotation, ref_velocity = reference[:3]
    height_error = (position[..., 2] - ref_position[..., 2]).abs()
    tilt_error = (rotation[..., 2, :] - ref_rotation[..., 2, :]).norm(dim=-1)
    planar_speed_error = (velocity[..., :2] - ref_velocity[..., :2]).norm(dim=-1)
    return after_push | (height_error > 0.15) | (tilt_error > 0.25) | (planar_speed_error > 1.0)


def recovery_forecast_loss(predicted, target, valid, recovery, horizons):
    """Supervise root drift, velocity and tilt at selected W rollout steps."""
    idx = torch.as_tensor(horizons, device=valid.device) - 1
    used = valid[:, idx] & recovery[:, None]
    count = used.sum().clamp_min(1)
    dp = predicted[0][:, idx] - target[0][:, idx]
    dv = predicted[2][:, idx] - target[2][:, idx]
    dg = predicted[1][:, idx, 2, :] - target[1][:, idx, 2, :]
    # Comparable scales for a short move in metres, speed in m/s and projected gravity.
    error = torch.stack((dp / 0.2, dv / 3.0, dg), dim=-2)
    error = torch.where(used[..., None, None], error, 0.)
    loss = F.smooth_l1_loss(error, torch.zeros_like(error), reduction="sum") / (9 * count)

    with torch.no_grad():
        position_error, speed_error, tilt_error = error.norm(dim=-1).sum(dim=(0, 1))
        predicted_xy, target_xy = predicted[2][:, idx, :2], target[2][:, idx, :2]
        moving = used & (target_xy.norm(dim=-1) >= 0.3)
        angle = F.cosine_similarity(predicted_xy, target_xy, dim=-1, eps=1e-4).clamp(-1., 1.).acos().rad2deg()
        metrics = {
            "wm/recovery_forecast_loss": loss.detach(),
            "wm/recovery_window_fraction": recovery.float().mean(),
            "wm/recovery_position_error_m": 0.2 * position_error / count,
            "wm/recovery_velocity_error_m_s": 3.0 * speed_error / count,
            "wm/recovery_tilt_error": tilt_error / count,
            "wm/recovery_direction_error_deg": torch.where(moving, angle, 0.).sum() / moving.sum().clamp_min(1),
            "wm/recovery_direction_samples": moving.sum(),
        }
    return loss, metrics
