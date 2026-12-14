"""Export the goal encoder and EMA Actor together; verify real SEED inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

from .config import project_path
from .inference import evaluation_split, load_models
from .seed import load_seed
from .task import SENSOR_GOAL_STRIDE, RobotMDP


class NativePolicy(nn.Module):
    def __init__(self, policy, slot_map, morphology, robot):
        super().__init__()
        self.policy = policy
        self.slots = slot_map
        self.robot = robot
        self.register_buffer("morph", morphology)
        self.register_buffer("mask", slot_map.mask)
        for name in ("native_sign", "native_to_slot", "slot_sign", "slot_to_native"):
            self.register_buffer(name, getattr(slot_map, name))

    def forward(self, observation_history, future_goal):
        history = self.slots.observation(observation_history)
        goal = self.slots.actor_goal(future_goal)
        batch = observation_history.shape[0]
        return self.slots.unpack(self.policy(history, goal, self.morph.expand(batch, -1), self.mask.expand(batch, -1),
                                             self.robot))


class SharedDeploymentPolicy(nn.Module):
    """Map right-padded native observations and actions by robot index."""

    def __init__(self, policy, maps, morphs, robot_norm):
        super().__init__()
        self.policy = policy
        self.maps = maps
        self.robot_norm = robot_norm
        self.action_dim = max(slots.native_dim for slots in maps)
        self.native_obs_dims = [policy.obs_dim - 3*(len(slots.names) - slots.native_dim) for slots in maps]
        goal_root_dim = 6 if policy.sensor_only else 15
        self.native_goal_dims = [goal_root_dim + 2*slots.native_dim for slots in maps]
        self.obs_dim = max(self.native_obs_dims)
        self.goal_dim = max(self.native_goal_dims)
        self.register_buffer("morphs", torch.stack(morphs))
        self.register_buffer("masks", torch.stack([slots.mask for slots in maps]))

    def forward(self, obs_history, future_goal, robot_index):
        rows = torch.arange(robot_index.shape[0], device=robot_index.device)
        histories = [slots.observation(obs_history[..., :dim])
                     for slots, dim in zip(self.maps, self.native_obs_dims, strict=True)]
        goals = [slots.actor_goal(future_goal[..., :dim])
                 for slots, dim in zip(self.maps, self.native_goal_dims, strict=True)]
        history = torch.stack(histories, dim=1)[rows, robot_index]
        goal = torch.stack(goals, dim=1)[rows, robot_index]
        action = self.policy(history, goal, self.morphs[robot_index], self.masks[robot_index],
                             robot_index if self.robot_norm else None)
        native = [F.pad(slots.unpack(action), (0, self.action_dim - slots.native_dim)) for slots in self.maps]
        return torch.stack(native, dim=1)[rows, robot_index]


def runtime(path):
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    opt.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])


def onnx_action(session, args):
    fields = {spec.name: x.detach().numpy() for spec, x in zip(session.get_inputs(), args, strict=True)}
    return session.run(["action"], fields)[0]


def _write_onnx(module, args, names, path):
    torch.onnx.export(module, args, str(path), input_names=names, output_names=["action"],
                      dynamic_axes={name: {0: "batch"} for name in (*names, "action")},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(str(path))


@torch.inference_mode()
def export_onnx(checkpoint, output, *, deployment=False):
    state, specs, maps, morphs, policy, _ = load_models(checkpoint)
    cfg = state["config"]
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    t, j = cfg["training"], len(state["slots"])
    hist, goals = t["history_frames"], t["goal_frames"]
    obs_dim = policy.obs_dim
    root_tracking = t.get("root_tracking", False)
    robot_norm = t.get("robot_specific_normalization", False)
    obs_names = ["obs_history", "future_goal"]
    if deployment:
        graph = SharedDeploymentPolicy(policy, maps, morphs, robot_norm).eval()
        universal = out / "shared_deploy.onnx"
        example = (torch.zeros(2, hist, graph.obs_dim), torch.zeros(2, goals, graph.goal_dim),
                   torch.arange(2) % len(specs))
        names = obs_names + ["robot_index"]
    else:
        graph = policy
        universal = out / "shared.onnx"
        example = (torch.zeros(2, hist, obs_dim), torch.zeros(2, goals, policy.goal_frame_dim),
                   torch.zeros(2, 64), torch.ones(2, j))
        names = obs_names + ["morphology", "joint_mask"]
        if robot_norm:
            example += (torch.zeros(2, dtype=torch.long),)
            names.append("robot_index")
    _write_onnx(graph, example, names, universal)
    shared = runtime(universal)
    metadata = dict(format=2 if robot_norm else 1, checkpoint_iteration=state["iteration"], slots=state["slots"],
                    ctrl_dt=cfg["sim"]["ctrl_dt"], action_clip=cfg["sim"]["action_clip"],
                    quaternion="wxyz", rotation6d="first 2 rotation columns, flattened row-major",
                    shared_inputs=dict(obs_history=["batch", hist, obs_dim],
                                       future_goal=["batch", goals, policy.goal_frame_dim],
                                       morphology=["batch", 64], joint_mask=["batch", j]),
                    obs_layout=["q-default-zero_offset", "joint_velocity", "body_angular_velocity",
                                "projected_gravity", "previous_action", "relative_reference_rotation6d"],
                    obs_history_order="oldest first; duplicate episode-first observation on reset",
                    goal_layout=["heading_local_root_position_delta", "heading_local_root_rotation6d",
                                 "reference_body_linear_velocity", "reference_body_angular_velocity",
                                 "joint_angle", "0.1*joint_velocity"],
                    goal_window="future frames +1 through +10; clamp within clip",
                    control="target=default+scale*action+zero_offset; native MJCF joint order",
                    robots={})
    if policy.sensor_only:
        metadata["obs_layout"] = ["projected_gravity", "body_angular_velocity",
                                  "q-default-zero_offset", "joint_velocity", "previous_action"]
        metadata["goal_layout"] = ["joint_angle", "joint_velocity", "relative_reference_rotation6d"]
        metadata["goal_window"] = "t, t+5, ..., t+45; clamp within clip"
        metadata["goal_frame_stride"] = SENSOR_GOAL_STRIDE
        metadata["goal_rotation_frame"] = "transpose(current_root_rotation) @ reference_root_rotation"
    elif t.get("uni_aligned", False):
        metadata["obs_layout"] = ["q-default", "joint_velocity", "body_angular_velocity",
                                  "projected_gravity", "previous_action"]
    if root_tracking:
        metadata["obs_layout"] += ["heading_local_reference_root_position_error", "body_linear_velocity"]
    if t.get("obs_err") == "kp":
        metadata["obs_layout"] += ["wrist_ankle_position_error", "wrist_ankle_torso_orientation_error"]
        metadata["keypoint_observation"] = {
            "frame": "newest observation only",
            "body_order": ["left wrist", "right wrist", "left ankle", "right ankle", "torso"],
            "position": "observed minus reference in each pose's own root heading",
            "orientation": "SO(3) log of reference inverse times observed in each pose's own root heading",
        }
    if t.get("pi_ref_skip", False):
        metadata["action_reference"] = "The graph adds the next reference joint target as a native PD action"
    if robot_norm or deployment:
        metadata["shared_inputs"]["robot_index"] = ["batch"]
        metadata["robot_index"] = {spec.id: index for index, spec in enumerate(specs)}
        metadata["robot_index_dtype"] = "int64"
    if deployment:
        metadata.update(
            format=3, shared_model=universal.name,
            shared_inputs=dict(obs_history=["batch", hist, graph.obs_dim],
                               future_goal=["batch", goals, graph.goal_dim], robot_index=["batch"]),
            shared_outputs=dict(action=["batch", graph.action_dim]),
            control_hz=round(1 / cfg["sim"]["ctrl_dt"]),
            padding="Pad the trailing feature dimension of each native input with zeros.",
            action_layout="Use the first valid_action_dim outputs in robots[id].joints order. Padding is zero.",
        )
    report = {}
    mixed_batch = []
    manifest = project_path(cfg["dataset"]["manifest"])
    for robot, (spec, sm, morph) in enumerate(zip(specs, maps, morphs, strict=True)):
        library = load_seed(manifest, spec, split=evaluation_split(cfg), cache_dtype=cfg["dataset"]["cache_dtype"])
        mdp = RobotMDP.from_training(spec, library, "cpu", t)
        frames = (library.clip_start + hist + 1).minimum(library.clip_end)
        history_frames = (frames[:, None] - torch.arange(hist-1, -1, -1)).maximum(library.clip_start[:, None])
        s = library.ref_state(history_frames)
        o = mdp.obs(s, torch.zeros_like(s[4]), torch.zeros(*history_frames.shape, spec.J+4), history_frames)
        g = mdp.actor_goal(frames, goals, s[1][:, -1])
        model = NativePolicy(policy, sm, morph, robot).eval()
        metadata["robots"][spec.id] = dict(spec.metadata(), mask=sm.mask.tolist(),
                                           native_to_slot=sm.native_to_slot.tolist(), morphology=morph.tolist(),
                                           native_inputs=dict(obs_history=["batch", hist, mdp.obs_dim],
                                                              future_goal=["batch", goals, mdp.actor_goal_frame_dim]))
        expected = model(o, g).numpy()
        if deployment:
            args = (F.pad(o, (0, graph.obs_dim - o.shape[-1])), F.pad(g, (0, graph.goal_dim - g.shape[-1])),
                    torch.full((len(o),), robot, dtype=torch.long))
            action = onnx_action(shared, args)
            np.testing.assert_allclose(action[:, :spec.J], expected, atol=3e-5, rtol=1e-4)
            padding = action[:, spec.J:]
            np.testing.assert_array_equal(padding, np.zeros_like(padding))
            one = onnx_action(shared, tuple(x[:1] for x in args))
            np.testing.assert_allclose(one, action[:1], atol=3e-5, rtol=1e-4)
            padded = np.pad(expected[:1], ((0, 0), (0, graph.action_dim - spec.J)))
            mixed_batch.append((tuple(x[:1] for x in args), padded))
            metadata["robots"][spec.id]["valid_action_dim"] = spec.J
            rotation = mdp.relative_rotation_slice
            if rotation is not None:
                metadata["robots"][spec.id]["relative_rotation6d_slice"] = [rotation.start, rotation.stop]
            if policy.sensor_only:
                metadata["robots"][spec.id]["goal_relative_rotation6d_slice"] = [2*spec.J, 2*spec.J + 6]
            report[spec.id] = dict(samples=len(o), native_action_dim=spec.J,
                                   torch_shared_max_abs_error=float(np.max(np.abs(action[:, :spec.J]-expected))))
            continue
        path = out / f"{spec.id}.onnx"
        _write_onnx(model, (o[:2], g[:2]), obs_names, path)
        native = onnx_action(runtime(path), (o, g))
        args = (sm.observation(o), sm.actor_goal(g), morph.expand(len(o), -1), sm.mask.expand(len(o), -1))
        if robot_norm:
            args += (torch.full((len(o),), robot, dtype=torch.long),)
        slots = onnx_action(shared, args)
        translated = sm.unpack(torch.from_numpy(slots)).numpy()
        masked = slots[:, sm.mask.numpy() == 0]
        np.testing.assert_allclose(native, expected, atol=3e-5, rtol=1e-4)
        np.testing.assert_allclose(translated, expected, atol=3e-5, rtol=1e-4)
        np.testing.assert_array_equal(masked, np.zeros_like(masked))
        report[spec.id] = dict(samples=len(o), native_action_dim=spec.J,
                               torch_native_max_abs_error=float(np.max(np.abs(native-expected))),
                               torch_shared_max_abs_error=float(np.max(np.abs(translated-expected))),
                               onnx_shared_vs_native_max_abs_error=float(np.max(np.abs(translated-native))))
        metadata["robots"][spec.id]["onnx"] = path.name
    if deployment:
        args, expected = zip(*mixed_batch, strict=True)
        action = onnx_action(shared, tuple(torch.cat(x) for x in zip(*args, strict=True)))
        np.testing.assert_allclose(action, np.concatenate(expected), atol=3e-5, rtol=1e-4)
        exported = onnx.load(universal)
        exported.graph.output[0].type.tensor_type.shape.dim[1].dim_value = graph.action_dim
        onnx.helper.set_model_props(exported, {"multi_robot_mimic.deployment": json.dumps(metadata)})
        onnx.save(exported, universal)
        onnx.checker.check_model(str(universal))
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (out / "parity.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--deployment", action="store_true", help="Export one ONNX with padded native I/O and robot index")
    args = ap.parse_args()
    export_onnx(args.checkpoint, args.output, deployment=args.deployment)


if __name__ == "__main__":
    main()
