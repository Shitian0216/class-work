"""Batched evaluation adapter for the uploaded G1 sim2sim controller."""
from collections import deque
from dataclasses import replace
import json

import mujoco
import numpy as np
import onnx
from onnx.numpy_helper import to_array
import torch
from torch.nn import functional as F

from .geometry import quat_to_mat, so3_exp


def heading(rotation):
    return torch.atan2(rotation[..., 1, 0], rotation[..., 0, 0])


def tilt_with_heading(down, yaw):
    gx, gy, gz = down.unbind(-1)
    roll = torch.atan2(-gy, -gz)
    pitch = torch.atan2(gx, torch.hypot(gy, gz))
    cy, sy = yaw.cos(), yaw.sin()
    cp, sp = pitch.cos(), pitch.sin()
    cr, sr = roll.cos(), roll.sin()
    return torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr,
                        sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr,
                        -sp, cp * sr, cp * cr), dim=-1).unflatten(-1, (3, 3))


class BundleController:
    """Preserve the uploaded control, goal layout and two-second gyro window."""

    def __init__(self, bundle, seed_spec, device):
        interface = json.loads((bundle / "interface.json").read_text())
        model_path = bundle / "model" / "scene.xml"
        model = mujoco.MjModel.from_xml_path(str(model_path))
        names = tuple(seed_spec.joint_names)
        sensor_names = interface["joint_names"]
        action_names = interface["action_joint_names"]
        if set(names) != set(sensor_names) or set(names) != set(action_names):
            raise ValueError("Uploaded G1 joint names disagree with the SEED joint map")
        prefixed_names = tuple(f"robot/{name}" for name in names)
        joint_ids = [model.joint(name).id for name in prefixed_names]
        root = model.body("robot/pelvis").id
        imu = model.site("robot/imu_in_pelvis")
        if (model.jnt_bodyid[0] != root or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE
                or imu.bodyid != root or not np.allclose(imu.quat, [1, 0, 0, 0])
                or not np.isclose(model.opt.timestep, 0.005)):
            raise ValueError("Expected the bundle's aligned pelvis IMU and 5 ms physics")
        self.actuator_order = [joint_ids.index(int(j)) for j in model.actuator_trnid[:, 0]]
        if sorted(self.actuator_order) != list(range(len(names))):
            raise ValueError("Expected one position actuator for every G1 joint")
        action_indices = [action_names.index(n) for n in names]
        sensor_indices = [names.index(n) for n in sensor_names]
        action_to_native = lambda field: np.asarray(interface[field])[action_indices]
        self.spec = replace(
            seed_spec, model=model, xml=str(model_path), root_body="robot/pelvis",
            joint_names=prefixed_names, tracked=tuple(f"robot/{n}" for n in seed_spec.tracked),
            style_bodies=tuple(f"robot/{n}" for n in seed_spec.style_bodies),
            q_addr=model.jnt_qposadr[joint_ids], v_addr=model.jnt_dofadr[joint_ids],
            lower=model.jnt_range[joint_ids, 0], upper=model.jnt_range[joint_ids, 1],
            plane=int(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE).item()),
            default=action_to_native("action_offset"), scale=action_to_native("action_scale"),
            kp=action_to_native("kp"), kd=action_to_native("kd"), effort=action_to_native("effort_limit"),
            control_source="uploaded sim2sim bundle",
        )
        self.sensor_indices = torch.tensor(sensor_indices, device=device)
        self.action_indices = torch.tensor(action_indices, device=device)
        self.default = torch.tensor(interface["q_default"], dtype=torch.float32, device=device)
        self.preview = 5 * torch.arange(10, device=device)
        graph = onnx.load(bundle / "policy.onnx").graph
        self.weights = {x.name: torch.from_numpy(to_array(x).copy()).to(device) for x in graph.initializer}
        with np.load(bundle / "test_vectors.npz", allow_pickle=False) as vectors:
            actual = self.network(torch.from_numpy(vectors["obs"]).to(device))
            np.testing.assert_allclose(actual.detach().cpu().numpy(), vectors["action"], atol=2e-4, rtol=2e-4)

    def reset(self):
        self.history = None
        self.anchors = deque(maxlen=101)
        self.integral = None
        self.previous_gyro = None
        self.last_action = None

    def network(self, obs):
        blocks = obs[:, :930].split((30, 30, 290, 290, 290), dim=-1)
        history = torch.cat([part.reshape(len(obs), 10, -1) for part in blocks], dim=-1)
        weights = self.weights
        history = (history - weights["obs_normalizer._mean"]) / weights["onnx::Div_338"]
        target = (obs[:, 930:] - weights["goal_normalizer._mean"]) / weights["onnx::Div_339"]

        def mlp(x, name):
            for layer in (0, 3, 6, 9, 12):
                key = f"{name}.{layer}"
                x = F.linear(x, weights[key + ".weight"], weights[key + ".bias"])
                if layer < 12:
                    norm = f"{name}.{layer + 1}"
                    x = F.gelu(F.layer_norm(x, (x.shape[-1],), weights[norm + ".weight"], weights[norm + ".bias"]))
            return x

        return mlp(torch.cat((mlp(target, "encoder").tanh(), history.flatten(1)), dim=-1), "decoder")

    def action(self, env):
        r = quat_to_mat(F.normalize(env.qpos[:, 3:7], dim=-1))
        down = -r[:, 2]
        gyro = env.qvel[:, 3:6]
        if self.previous_gyro is None:
            self.integral = torch.eye(3, device=r.device, dtype=torch.float64)
            self.last_action = env.a_prev.new_zeros(env.a_prev.shape)
        else:
            self.integral = self.integral @ so3_exp(0.01 * (gyro.double() + self.previous_gyro))
        self.previous_gyro = gyro.double()

        end = env.motion.clip_end[env.motion.clip_id[env.f]]
        frames = (env.f[:, None] + self.preview).minimum(end[:, None])
        _, reference, _, _, q, dq = env.motion.ref_state(frames)
        anchor = tilt_with_heading(down.double(), heading(reference[:, 0]).double())
        self.anchors.append(anchor @ self.integral.transpose(-1, -2))
        attitude = tilt_with_heading(down.double(), heading(self.anchors[0] @ self.integral))
        relative = (attitude.float().transpose(-1, -2)[:, None] @ reference)[..., :2].flatten(1)
        q = q.index_select(-1, self.sensor_indices)
        dq = dq.index_select(-1, self.sensor_indices)
        targets = torch.cat((q, dq), dim=-1).flatten(1)
        measured_q = env.qpos[:, env.qadr].index_select(-1, self.sensor_indices)
        measured_dq = env.qvel[:, env.vadr].index_select(-1, self.sensor_indices)
        sensor = torch.cat((down, gyro, measured_q - self.default, measured_dq, self.last_action), dim=-1)
        if self.history is None:
            self.history = sensor[:, None].expand(-1, 10, -1)
        else:
            self.history = torch.cat((self.history[:, 1:], sensor[:, None]), dim=1)
        blocks = [part.flatten(1) for part in self.history.split((3, 3, 29, 29, 29), dim=-1)]
        self.last_action = self.network(torch.cat((*blocks, targets, relative), dim=-1))
        return self.last_action.index_select(-1, self.action_indices)
