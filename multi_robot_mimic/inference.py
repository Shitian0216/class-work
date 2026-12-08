"""Load EMA Actor and shared dynamics without creating training state."""
import hashlib

import torch

from . import network_base as uni

from .config import project_path
from .networks import Policy, WorldModel
from .robot import SlotMap, load_robot, morphology, semantic_union


def load_models(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return models_from_checkpoint(state)


def models_from_checkpoint(state, *, include_world=True, eval_device=None):
    if state["format"] != 1:
        raise ValueError("Unexpected checkpoint format")
    if state["joint_updates"] == 0:
        raise ValueError("The checkpoint has only W warmup; there is no trained EMA Actor")
    cfg = state["config"]
    path = project_path(cfg["dataset"].get("packed_index") or cfg["dataset"]["manifest"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != state["manifest_sha256"]:
        raise ValueError("Manifest changed since the checkpoint was saved")
    specs = [load_robot(r, cfg["sim"]) for r in cfg["robots"]]
    slots = semantic_union(specs)
    if slots != state["slots"]:
        raise ValueError("Checkpoint and runtime slot maps differ")
    j = len(slots)
    training = cfg["training"]
    use_uni_bf16 = (training.get("uni_aligned", False) and cfg["world_model"]["amp"] == "bf16"
                    and eval_device is not None and torch.device(eval_device).type == "cuda")
    uni.AMP_DTYPE = torch.bfloat16 if use_uni_bf16 else None
    policy = Policy(training, j, cfg["sim"]["action_clip"], len(specs)).eval().requires_grad_(False)
    policy.load_state_dict({k.removeprefix("module."): v for k, v in state["ema"].items()
                            if k.startswith("module.")})
    world = None
    if include_world:
        world = WorldModel(cfg["world_model"], j, len(specs), cfg["sim"]["ctrl_dt"],
                           training["morphology_dim"],
                           robot_norm=training.get("robot_specific_normalization", False),
                           payload=cfg["sim"].get("wrist_payload", 0) > 0,
                           learn_termination=bool(cfg.get("getup"))).eval().requires_grad_(False)
        world.load_state_dict(state["world"])
    maps = [SlotMap(s, slots, "cpu", sensor_only=policy.sensor_only) for s in specs]
    morphs = [morphology(s, slots, m) for s, m in zip(specs, maps, strict=True)]
    return state, specs, maps, morphs, policy, world


def evaluation_split(cfg, split=None):
    return split or cfg["evaluation"].get("split", "validation")
