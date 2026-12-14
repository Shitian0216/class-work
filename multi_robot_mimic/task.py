"""Variable-DoF observations and native FK heads."""
import torch

from .config import normalize_noise_profile, normalize_training
from .rotation_math import quat_from_euler_xyz
from .morph_constants import HUMAN_JITTER, OBS_NOISE
from .geometry import (
    mat_to_6d, matmul, matvec, quat_to_mat, so3_log, yaw_mat,
)
from .tracking_mdp import (
    MDP, NUM_J as UNI_NUM_J, OBS_NOISE as UNI_OBS_NOISE, RewardCfg,
)

from .robot import tensor

KEYPOINT_OBS_DIM = 27
SENSOR_GOAL_STRIDE = 5


def observation_dim(joints, root_tracking, keypoint_obs, uni_aligned, sensor_only=False):
    if uni_aligned or sensor_only:
        return 6 + 3 * joints
    return 12 + 3 * joints + 6 * root_tracking + KEYPOINT_OBS_DIM * keypoint_obs


def orient_actor_goal(reference, rotation):
    """Express the reference orientation window in the current root frame."""
    joints, columns = reference[..., :-6], reference[..., -6:].unflatten(-1, (3, 2))
    relative = matmul(rotation.transpose(-1, -2).unsqueeze(-3), columns)
    return torch.cat((joints, relative.flatten(-2)), -1)


class RobotMDP(MDP):
    # reward(), termination() and soft_termination() are the official ones.
    def __init__(self, spec, motion, device, *, root_tracking=False, noise_profile="uni", keypoint_obs=False,
                 uni_aligned=False, sensor_only=False):
        noise_profile = normalize_noise_profile(noise_profile)
        self.kin, self.motion, self.cfg = motion.kin, motion, RewardCfg()
        self.default_q = tensor(spec.default, device)
        self.num_joints = j = spec.J
        self.context_dim = j + 4
        self.root_tracking = root_tracking
        self.keypoint_obs = keypoint_obs
        self.uni_aligned = uni_aligned
        self.sensor_only = sensor_only
        self.obs_dim = observation_dim(j, root_tracking, keypoint_obs, uni_aligned, sensor_only)
        self.goal_frame_dim = 15 + 2 * j
        self.actor_goal_frame_dim = 6 + 2 * j if sensor_only else self.goal_frame_dim
        middle = (self.kin.q_lo + self.kin.q_hi) / 2
        half = (self.kin.q_hi - self.kin.q_lo) / 2 * self.cfg.soft_limit_factor
        self.soft_lo, self.soft_hi = middle - half, middle + half
        sensor_widths = ([OBS_NOISE["joint_pos"]]*j + [OBS_NOISE["joint_vel"]]*j
                         + [OBS_NOISE["ang_vel"]]*3 + [OBS_NOISE["gravity"]]*3 + [0.0]*j)
        geometric_noise = noise_profile in ("geometric_noise", "sensor_noise")
        root_widths = [0.0 if geometric_noise else 0.05]*6
        if root_tracking:
            root_widths += [0.0]*6 if geometric_noise else [0.01]*3 + [0.05]*3
        if keypoint_obs:
            # PartyMimic's joint interface adds four position and five orientation errors.
            root_widths += [0.01]*12 + [0.05]*15
        self.obs_noise = tensor(sensor_widths + root_widths, device)
        if noise_profile == "uni_official":
            # Reuse Uni's observation half-widths in native joint order. The six
            # extra root-tracking inputs are local additions and stay clean.
            self.obs_noise = torch.cat((UNI_OBS_NOISE[:1].expand(j),
                UNI_OBS_NOISE[UNI_NUM_J:UNI_NUM_J+1].expand(j),
                UNI_OBS_NOISE[2*UNI_NUM_J:2*UNI_NUM_J+6],
                UNI_OBS_NOISE[2*UNI_NUM_J+6:2*UNI_NUM_J+7].expand(j),
                UNI_OBS_NOISE[-6:], torch.zeros(6*root_tracking))).to(device)
        self.relative_rotation_slice = slice(3*j + 6, 3*j + 12)
        if sensor_only:
            self.obs_noise = tensor([0.05]*3 + [0.2]*3 + [0.01]*j + [0.5]*j + [0.0]*j, device)
            self.relative_rotation_slice = None
        elif uni_aligned:
            self.obs_noise = self.obs_noise[:self.obs_dim]
            self.relative_rotation_slice = None
        self.rotation_jitter = (tensor([HUMAN_JITTER["rot_rp"]]*2 + [HUMAN_JITTER["rot_yaw"]], device)
                                if noise_profile == "geometric_noise" and self.relative_rotation_slice is not None
                                else None)

    @classmethod
    def from_training(cls, spec, motion, device, training, **kwargs):
        training = normalize_training(training)
        return cls(spec, motion, device, root_tracking=training.get("root_tracking", False),
                   noise_profile=training.get("observation_noise_profile", "uni"),
                   keypoint_obs=training.get("obs_err") == "kp",
                   uni_aligned=training.get("uni_aligned", False),
                   sensor_only=training.get("sensor_only", False), **kwargs)

    def actor_reference(self, frames, count):
        # Preview t, t+5, ... t+45 and hold the last frame at clip end.
        offsets = SENSOR_GOAL_STRIDE * torch.arange(count, device=frames.device)
        end = self.motion.clip_end[self.motion.clip_id[frames]]
        _, rotation, _, _, q, qd = self.motion.ref_state(
            (frames[..., None] + offsets).minimum(end[..., None])
        )
        return torch.cat((q, qd, mat_to_6d(rotation)), -1)

    def actor_goal(self, frames, count, rotation):
        if self.sensor_only:
            return orient_actor_goal(self.actor_reference(frames, count), rotation)
        return self.goal(frames.flatten(), count).reshape(*frames.shape, count, self.goal_frame_dim)

    def add_noise(self, obs):
        noisy = super().add_noise(obs)
        if self.rotation_jitter is None:
            return noisy
        first, second = obs[..., self.relative_rotation_slice].unflatten(-1, (3, 2)).unbind(-1)
        relative = torch.stack((first, second, torch.linalg.cross(first, second, dim=-1)), dim=-1)
        angles = (2 * torch.rand_like(first) - 1) * self.rotation_jitter
        jitter = quat_to_mat(quat_from_euler_xyz(*angles.unbind(-1)))
        # Same right composition as MorphMimic's human goal, applied to our relative rotation.
        noisy[..., self.relative_rotation_slice] = mat_to_6d(matmul(relative, jitter))
        return noisy

    def obs(self, state, previous_action, context, frames):
        position, rotation, velocity, w, q, qd = state
        rt = rotation.transpose(-1, -2)
        if self.sensor_only:
            sensed_q = q - context[..., 1:1+self.num_joints]
            return torch.cat((-rotation[..., 2, :], matvec(rt, w), sensed_q - self.default_q,
                              qd, previous_action), -1)
        if self.uni_aligned:
            # Uni's proprioceptive channels in the shared slot interface order.
            return torch.cat((q - self.default_q, qd, matvec(rt, w), -rotation[..., 2, :], previous_action), -1)
        ref_position, ref_rotation = self.motion.ref_state(frames)[:2]
        relative = mat_to_6d(matmul(rt, ref_rotation))
        sensed_q = q - context[..., 1:1+self.num_joints]
        parts = (sensed_q - self.default_q, qd,
                 matvec(rt, w), -rotation[..., 2, :], previous_action, relative)
        if self.root_tracking:
            heading_t = yaw_mat(rotation).transpose(-1, -2)
            parts += (matvec(heading_t, ref_position - position), matvec(rt, velocity))
        if self.keypoint_obs:
            parts += (self.keypoint_error(rotation, sensed_q, frames, ref_position, ref_rotation),)
        return torch.cat(parts, -1)

    def keypoint_error(self, rotation, q, frames, ref_position, ref_rotation):
        # PartyMimic MDP.kp_err. Torso carries the head in the released joint interface.
        kp = self.kin.style_indices
        zeros = q.new_zeros((*q.shape[:-1], 3))
        local_r = matmul(yaw_mat(rotation).transpose(-1, -2), rotation)
        p, r, _, _ = self.kin.forward(zeros, local_r, zeros, zeros, q, torch.zeros_like(q))
        ref_p, ref_r, _, _ = self.motion.body_state(frames)
        heading_t = yaw_mat(ref_rotation).transpose(-1, -2).unsqueeze(-3)
        dp = p[..., kp[1:], :] - matvec(heading_t, ref_p[..., kp[1:], :] - ref_position.unsqueeze(-2))
        goal_r = matmul(heading_t, ref_r[..., kp, :, :])
        rot_err = so3_log(matmul(goal_r.transpose(-1, -2), r[..., kp, :, :]))
        return torch.cat((dp.flatten(-2), rot_err[..., 1:, :].flatten(-2), rot_err[..., 0, :]), -1)

    def style_features(self, state, after, dt=0.02):
        return style_features(state, after, self.kin.forward(*state), self.kin.forward(*after),
                              self.kin.style_indices, dt)

    def expert_style(self, frames, after, dt=0.02):
        return style_features(self.motion.ref_state(frames), self.motion.ref_state(after),
                              self.motion.body_state(frames), self.motion.body_state(after),
                              self.kin.style_indices, dt)


STYLE_DIM = 28


def style_features(s, s1, fk, fk1, indices, dt):
    torso, *ends = indices
    # Remove horizontal pose before computing endpoint motion; use the same
    # frame of reference for policy states and cached expert states.
    h = yaw_mat(s[1]).transpose(-1, -2)
    p = matvec(h.unsqueeze(-3), fk[0][..., ends, :] - s[0].unsqueeze(-2))
    p1 = matvec(h.unsqueeze(-3), fk1[0][..., ends, :] - s1[0].unsqueeze(-2))
    tilt = matvec(h, fk[1][..., torso, :, 2])
    return torch.cat((s[0][..., 2:3], tilt, p.flatten(-2), ((p1 - p) / dt).flatten(-2)), -1)
