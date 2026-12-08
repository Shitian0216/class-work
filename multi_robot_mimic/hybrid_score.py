"""Full-motion tracking scores on native multi-robot MuJoCo states."""
import numpy as np
import torch

from .hybrid_reward import (
    _reanchor_targets, rotation_error_magnitude, tracking_reward,
)
from .geometry import mat_to_quat

from .task import RobotMDP

# MJLab MotionCommand._update_metrics, in column order.
TRACKING_ERRORS = (
    "error_anchor_pos", "error_anchor_rot", "error_anchor_lin_vel", "error_anchor_ang_vel",
    "error_body_pos", "error_body_rot", "error_body_lin_vel", "error_body_ang_vel",
    "error_joint_pos", "error_joint_vel",
)


class MotionTrackingScore(RobotMDP):
    # Two anchor rewards at 0.5 and four body rewards at 1.0, at 50 Hz.
    dt = 0.02
    max_step_reward = 5.0 * dt
    num_bodies = 14

    def tracked_bodies(self, body_state):
        # The first 14 entries are the G1 tracking links or their homologues.
        # T800 also tracks its two head links for its local training reward.
        p, r, v, w = body_state
        n = self.num_bodies
        return p[..., :n, :], r[..., :n, :, :], v[..., :n, :], w[..., :n, :]

    def reward(self, state, frames, action, previous_action, terms=False, *, imagined=False):
        position, rotation, linear, angular = self.tracked_bodies(self.kin.forward(*state))
        ref_position, ref_rotation, ref_linear, ref_angular = self.tracked_bodies(self.motion.body_state(frames))
        root = torch.cat((position[..., 0, :], mat_to_quat(rotation[..., 0, :, :])), -1)
        joints = torch.cat(state[-2:], -1)
        limits = torch.stack((self.soft_lo, self.soft_hi), -1)
        return tracking_reward(
            root, position, rotation, linear, angular, joints, action, previous_action,
            ref_position, mat_to_quat(ref_rotation), ref_linear, ref_angular, limits,
            self.dt, return_terms=terms, imagined=imagined,
        )

    def anchor_errors(self, state, frames):
        position, rotation = self.motion.ref_state(frames)[:2]
        height_error = (state[0][..., 2] - position[..., 2]).abs()
        gravity_z_error = (state[1][..., 2, 2] - rotation[..., 2, 2]).abs()
        return height_error, gravity_z_error

    def tracking_errors(self, state, frames):
        p, r, v, w = self.tracked_bodies(self.kin.forward(*state))
        rp, rr, rv, rw = self.tracked_bodies(self.motion.body_state(frames))
        root = torch.cat((p[:, 0], mat_to_quat(r[:, 0])), dim=-1)
        relative_p, relative_r, _, _ = _reanchor_targets(rp, mat_to_quat(rr), rv, rw, root)
        reference = self.motion.ref_state(frames)
        return torch.stack((
            (p[:, 0] - rp[:, 0]).norm(dim=-1),
            rotation_error_magnitude(r[:, 0], rr[:, 0]),
            (v[:, 0] - rv[:, 0]).norm(dim=-1),
            (w[:, 0] - rw[:, 0]).norm(dim=-1),
            (p - relative_p).norm(dim=-1).mean(-1),
            rotation_error_magnitude(r, relative_r).mean(-1),
            (v - rv).norm(dim=-1).mean(-1),
            (w - rw).norm(dim=-1).mean(-1),
            (state[4] - reference[4]).norm(dim=-1),
            (state[5] - reference[5]).norm(dim=-1),
        ), dim=-1)

    def termination(self, state, frames):
        # MJLab's bad_anchor_pos_z_only and bad_anchor_ori. Yaw is excluded.
        height_error, gravity_z_error = self.anchor_errors(state, frames)
        return (height_error > 0.25) | (gravity_z_error > 0.8)

    def soft_termination(self, state, frames):
        # The same normalized thresholds as the Camtrixxx world-model env.
        height_error, gravity_z_error = self.anchor_errors(state, frames)
        error = torch.maximum(height_error / 0.25, gravity_z_error / 0.8)
        return torch.sigmoid((error - 1.0) / 0.05)


def set_benchmark_foot_friction(spec):
    model = spec.model
    feet = {model.body(name).id for name in spec.style_bodies[-2:]}
    foot_bodies = np.zeros(model.nbody, dtype=bool)
    for body in range(1, model.nbody):
        foot_bodies[body] = body in feet or foot_bodies[model.body_parentid[body]]
    contacts = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    affected = foot_bodies[model.geom_bodyid] & contacts
    model.geom_friction[affected, 0] = 1.0
    # Explicit contact pairs can override the participating geoms' friction.
    floor_pairs = (
        ((model.pair_geom1 == spec.plane) & affected[model.pair_geom2])
        | ((model.pair_geom2 == spec.plane) & affected[model.pair_geom1])
    )
    model.pair_friction[floor_pairs, :2] = 1.0
