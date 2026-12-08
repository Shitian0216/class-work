"""Flat-ground reward from PartyMimic adapted to the shared native-DoF SEED interface."""

from dataclasses import dataclass

import numpy as np
import torch

from .geometry import (
    matmul as mm3, matvec as mv3, rot_angle_sq, yaw_mat,
)

from .task import RobotMDP

CONTROL_DT = 0.02
CONTACT_Z = 0.045


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""


class PartyTrainingMDP(RobotMDP):
    def __init__(self, spec, motion, device, recipe, *, wrist_payload=0.0):
        super().__init__(spec, motion, device, noise_profile="partymimic", keypoint_obs=True)
        base, scale = RewardCfg(), recipe["std_scale"]
        self.cfg = RewardCfg(
            body_pos_std=base.body_pos_std * scale,
            body_ori_std=base.body_ori_std * scale,
            root_pos_std=base.root_pos_std * scale,
            root_ori_std=base.root_ori_std * scale,
            w_wrist=recipe["wrist_kernel"],
            wrist_std=base.body_pos_std * scale * recipe["wrist_std_mult"],
        )
        self.context_dim += 2 * (wrist_payload > 0)
        self.wrists, self.feet = self.kin.style_indices[1:3], self.kin.style_indices[3:5]
        self.set_motion(motion)

    @torch.no_grad()
    def set_motion(self, motion):
        self.motion, self.kin = motion, motion.kin
        # PartyMimic MotionLib.set_ref_contact: each clip has its own floor estimate.
        z = motion._body_p[:, self.feet, 2].float()
        speed = motion._body_v[:, self.feet, :2].float().norm(dim=-1)
        z_host = z.cpu().numpy()
        ranges = zip(motion.clip_start.tolist(), motion.clip_len.tolist(), strict=True)
        floor = np.stack([np.quantile(z_host[start:start + length], 0.05, axis=0)
                          for start, length in ranges])
        heights = torch.as_tensor(floor, device=z.device, dtype=z.dtype)[motion.clip_id]
        self.ref_contact = (z < heights + 0.015) & (speed < 0.5)

    def link_tracking_error(self, state, f):
        p, r, *_ = state
        ref_p, ref_r = self.motion.ref_state(f)[:2]
        bp = self.kin.forward(*state)[0]
        relative_heading = yaw_mat(mm3(r, ref_r.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], ref_p[..., 2:3]), -1)
        ref_link = self.motion.body_state(f)[0]
        target = anchor.unsqueeze(-2) + mv3(relative_heading.unsqueeze(-3), ref_link - ref_p.unsqueeze(-2))
        return mv3(yaw_mat(r).transpose(-1, -2).unsqueeze(-3), target - bp).flatten(-2)

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.ref_state(f)[:2]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        mbp, mbR, mbv, mbw = m.body_state(f)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        def track(c):
            return (
                torch.exp(-e_pos / c.body_pos_std**2)
                + torch.exp(-e_ori / c.body_ori_std**2)
                + torch.exp(-e_lv / c.body_linvel_std**2)
                + torch.exp(-e_av / c.body_angvel_std**2)
                + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )

        r_track = track(c)
        if c.w_wrist > 0:
            e_wr = ((ref_bp - bp)[..., self.wrists, :] ** 2).sum(-1).mean(-1)
            r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if w_contact > 0:
            fz = bp[..., self.feet, 2]
            c_sim = torch.sigmoid((CONTACT_Z - fz) / 0.005)
            c_ref = self.ref_contact[f].float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            }
        return r
