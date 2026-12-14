"""Configuration shared by preparation, training, evaluation and export."""
import json
import math
from pathlib import Path
import yaml

from . import ROOT


def project_path(path):
    return (ROOT / path).resolve()


def _merge(base, override):
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def normalize_noise_profile(profile):
    return {
        "camtrixxx": "proprioceptive",
        "morphmimic": "geometric_noise",
        "morphmimic_teacher": "sensor_noise",
    }.get(profile, profile)


def normalize_training(training):
    training = dict(training)
    if "camtrixxx_proprio" in training:
        training.setdefault("sensor_only", training.pop("camtrixxx_proprio"))
    for key, old, new in (
        ("recipe", "camtrixxx_clean50", "full_motion"),
        ("precision", "hybrid_supermimic", "mixed_bf16"),
    ):
        if training.get(key) == old:
            training[key] = new
    if "observation_noise_profile" in training:
        training["observation_noise_profile"] = normalize_noise_profile(training["observation_noise_profile"])
    return training


def load_config(path, *, base=None):
    path = Path(path).resolve()
    raw = path.read_text()
    cfg = json.loads(raw) if path.suffix == ".json" else yaml.safe_load(raw)
    parent = cfg.pop("extends", None)
    if base is not None and "training" in base:
        base = dict(base, training=normalize_training(base["training"]))
    if "training" in cfg:
        cfg["training"] = normalize_training(cfg["training"])
    if parent is not None:
        base = load_config(path.parent / parent, base=base)
    return _merge(base, cfg) if base is not None else cfg


def validate_getup_push(push):
    ranges = (push["interval_s"], push["speed_m_s"], push["down_speed_m_s"])
    if (any(len(bounds) != 2 or not 0 < bounds[0] <= bounds[1] < math.inf for bounds in ranges)
            or not 0 <= push["angular_speed_rad_s"] < math.inf
            or not 0 <= push["down_probability"] <= 1):
        raise ValueError("Invalid Get-up push parameters")


def validate(cfg, workers=1):
    robots, data, sim = (cfg[k] for k in ("robots", "dataset", "sim"))
    t, w = normalize_training(cfg["training"]), cfg["world_model"]
    d = cfg.get("discriminator", {"enabled": False})
    if not robots or len({r["id"] for r in robots}) != len(robots):
        raise ValueError("robots must contain distinct IDs")
    if any(r["num_envs"] < workers for r in robots):
        raise ValueError("num_envs must allow at least one environment per robot on every worker")
    if data["type"] != "seed" or data["control_hz"] != 50:
        raise ValueError("This implementation consumes 50 Hz SEED references")
    if sim["backend"] not in ("mjwarp", "mujoco") or sim["sim_dt"] != 0.005 or sim["ctrl_dt"] != 0.02:
        raise ValueError("Expected 4 x 5 ms substeps in MuJoCo/MJWarp")
    if (epa_horizon := sim.get("epa_horizon")) is not None and (type(epa_horizon) is not int or epa_horizon < 1):
        raise ValueError("epa_horizon must be a positive integer")
    if not 0 <= sim["lie_down_reset_prob"] <= 1 or sim["max_episode_steps"] < 1:
        raise ValueError("Invalid reset probability or episode length")
    if not 0 <= sim.get("clip_start_reset_prob", 0) <= 1:
        raise ValueError("Invalid clip-start reset probability")
    if data.get("packed_index") and data.get("shard_iterations", 0) < 1:
        raise ValueError("Packed SEED requires a positive shard_iterations")
    if "shards_per_batch" in data and not data.get("packed_index"):
        raise ValueError("shards_per_batch requires a packed SEED index")
    if data.get("reset_sampling") == "hybrid_return":
        if not data.get("host_packed") or not data.get("packed_index") or data.get("partymimic_sampling"):
            raise ValueError("Return-based sampling requires the full packed SEED bank")
        if ((sim["lie_down_reset_prob"] and not sim.get("robustness"))
                or sim.get("cover_clip_starts") or sim.get("clip_start_reset_prob")):
            raise ValueError("Return-based sampling uses its own reference-state resets")
    if robust := sim.get("robustness"):
        delay, latest = robust["push_step_range"]
        low, high = robust["push_speed_range"]
        if (not 1 <= delay <= latest or not 0 <= low <= high or not 0 <= robust["push_probability"] <= 1
                or min(robust["recovery_hold_steps"], robust["ramp_iterations"]) < 1):
            raise ValueError("Invalid robustness push schedule")
        if repeat := robust.get("repeat_push_step_range"):
            if not cfg.get("stubborn") or not (1 <= repeat[0] <= repeat[1]
                                                and robust.get("max_pushes_per_episode", 0) >= 2):
                raise ValueError("Repeated pushes require Stubborn and a valid repeat schedule")
    if data.get("reset_sampling") == "partymimic_cover" and not data.get("partymimic_sampling"):
        raise ValueError("Cover allocation requires PartyMimic reset sampling")
    if t.get("uni_aligned", False):
        if (data.get("reset_sampling") != "uni_return" or cfg.get("partymimic")
                or t.get("root_tracking") or t.get("obs_err") or t.get("clip_end_terminal")
                or sim.get("lie_down_reset_prob") or sim.get("cover_clip_starts")
                or sim.get("clip_start_reset_prob")):
            raise ValueError("Uni alignment uses its own reference resets, proprioception and full imagination windows")
    if "fail_reset" in data and not 0 <= data["fail_reset"] <= 1:
        raise ValueError("fail_reset must be between zero and one")
    if t.get("precision", "legacy") not in ("legacy", "mixed_bf16"):
        raise ValueError("Unknown training precision")
    lazy_reference = data.get("host_packed") or data.get("lazy_fk")
    if lazy_reference and not data.get("packed_index"):
        raise ValueError("On-demand FK requires a packed SEED index")
    host_cache_dtype = data.get("host_cache_dtype")
    if host_cache_dtype is not None and (
            host_cache_dtype != "float16" or host_cache_dtype != data.get("cache_dtype")
            or not data.get("host_packed")):
        raise ValueError("host_cache_dtype requires host_packed and matching float16 reference precision")
    if lazy_reference and cfg.get("partymimic"):
        raise ValueError("The PartyMimic contact reward requires the resident body cache")
    if cfg["replay"]["steps_per_env"] < max(t["history_frames"], w["window"]):
        raise ValueError("Replay too short for the observation history or W window")
    if t["initial_collect_steps"] < max(t["history_frames"], w["window"]):
        raise ValueError("Initial collection too short")
    if not 0 <= t["world_model_warmup_iterations"] <= t["iterations"]:
        raise ValueError("Invalid W warmup length")
    if t.get("observation_noise_profile", "uni") not in (
            "uni", "uni_official", "geometric_noise", "sensor_noise", "partymimic", "proprioceptive"):
        raise ValueError("Unknown observation_noise_profile")
    if t.get("observation_normalization", "clean") not in ("clean", "noisy"):
        raise ValueError("Expected clean or noisy observation_normalization")
    if not isinstance(t.get("resume_observation_noise_variance", False), bool):
        raise ValueError("resume_observation_noise_variance must be a boolean")
    if not 0 <= t.get("collect_det_frac", 0.0) <= 1:
        raise ValueError("collect_det_frac must be in [0, 1]")
    if not isinstance(t.get("clean_action_record", False), bool):
        raise ValueError("clean_action_record must be a boolean")
    if not math.isfinite(t["action_noise"]) or t["action_noise"] < 0:
        raise ValueError("action_noise must be finite and nonnegative")
    if t.get("resume_world_model_warmup_iterations", 0) < 0:
        raise ValueError("resume_world_model_warmup_iterations must be nonnegative")
    batches = [w["batch_windows"], t["imagination_batch"]]
    if d.get("enabled", True):
        batches.append(d["batch_pairs"])
    if min(batches) < len(robots) * workers:
        raise ValueError("Each total batch needs at least one sample per robot on every worker")
    if (t["z_dim"], t["morphology_dim"]) != (32, 64):
        raise ValueError("Expected 32D goal and 64D morphology")
    if t.get("ref_encoder", "mlp") not in ("mlp", "xattn"):
        raise ValueError("Expected an mlp or xattn reference encoder")
    if t["update_to_data_ratio"] <= 0 or min(w["updates_per_iteration"], t["imagination_steps"]) < 1:
        raise ValueError("Invalid update schedule")
    if t["imagination_batch"] // workers * t["imagination_steps"] < t["value_minibatches"]:
        raise ValueError("Too many Value minibatches for the local imagination batch")
    if w["amp"] not in ("bf16", "fp32"):
        raise ValueError("Expected bf16 or fp32 for W")
    uses_return_sampling = data.get("partymimic_sampling", False) or t.get("uni_aligned", False)
    if (t.get("bound_value", False) or uses_return_sampling) and not 0 < t["gamma"] < 1:
        raise ValueError("Bounded Value and return-based sampling require gamma between zero and one")
    for key in ("v_clip", "wm_guard", "v_guard"):
        value = t.get(key, 0.0)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if not isinstance(t.get("v_clip_raw", False), bool):
        raise ValueError("v_clip_raw must be a boolean")
    recipe = t.get("recipe", "legacy")
    if recipe not in ("legacy", "full_motion"):
        raise ValueError(f"Unknown training recipe: {recipe}")
    if t.get("sensor_only") and (
        t.get("root_tracking") or t.get("obs_err") or t.get("uni_aligned")
        or t.get("pi_ref_skip") or t["goal_frames"] != 10
    ):
        raise ValueError("Sensor-only tracking requires sensor-only observations and a ten-frame goal window")
    if recipe == "full_motion":
        if (data.get("reset_sampling") != "hybrid_return" or t.get("uni_aligned")
                or cfg.get("partymimic") or d.get("enabled", True)
                or any(t.get(key) for key in ("bound_value", "v_clip", "v_clip_raw", "wm_guard", "v_guard"))):
            raise ValueError("Full-motion tracking uses return-based resets and its own Value upper bound")
        if w["window"] < 2:
            raise ValueError("Full-motion world-model windows need at least two states")
    if getup := cfg.get("getup"):
        if (recipe != "full_motion" or cfg.get("stubborn") or sim.get("robustness")
                or sim["backend"] != "mjwarp" or data.get("reset_sampling") != "hybrid_return"
                or sim["lie_down_reset_prob"] or t.get("root_tracking")
                or "roban" not in {robot["id"] for robot in robots}):
            raise ValueError("SuperMimic Get-up requires the Roban tracking layout and MJWarp")
        if (getup["push_iteration"] < 0
                or not 0 < t["update_to_data_ratio"] <= 1
                or not 0 < t["gamma"] < 1
                or t["initial_collect_steps"] < w["window"]
                or cfg["replay"]["steps_per_env"] < w["window"]
                or not 0 <= getup["immune_probability"] <= 1
                or not 0 <= getup["lie_probability"] <= 1
                or len(getup["lie_pose_probs"]) != 3 or min(getup["lie_pose_probs"]) < 0
                or not math.isclose(sum(getup["lie_pose_probs"]), 1.)
                or len(getup["lie_height_m"]) != 2
                or not 0 < getup["lie_height_m"][0] <= getup["lie_height_m"][1] < math.inf):
            raise ValueError("Invalid SuperMimic Get-up curriculum or replay settings")
        validate_getup_push(getup["push"])
    if forecast := w.get("recovery_forecast"):
        horizons = forecast["horizons"]
        if (not cfg.get("getup") or not horizons or any(type(step) is not int or step < 1 for step in horizons)
                or list(horizons) != sorted(set(horizons))
                or horizons[-1] > w["window"]
                or type(forecast["push_lookback"]) is not int
                or not 0 < forecast["push_lookback"] < cfg["replay"]["steps_per_env"]
                or not 0 < forecast["loss_weight"] < math.inf):
            raise ValueError("World-model recovery forecasting requires Get-up and valid replay horizons")
    if stubborn := cfg.get("stubborn"):
        paper_dynamics = stubborn.get("paper_dynamics")
        if (recipe != "full_motion" or not (sim.get("robustness") or paper_dynamics)
                or t.get("root_tracking") or t.get("sensor_only")
                or t.get("clip_end_terminal") or sim["lie_down_reset_prob"] or not 0 < t["gamma"] < 1):
            raise ValueError("The 76k Stubborn fine-tune needs the original sensor layout and natural resets")
        if not (0 <= stubborn["termination_probability"] <= 1
                and 0 <= stubborn.get("replay_unstable_fraction", 0.) <= 1
                and 0 < stubborn["orientation_threshold_rad"] <= math.pi
                and min(stubborn[k] for k in ("height_threshold_m", "success_error_m", "weight_increase",
                                              "weight_decrease", "bin_frames", "sampler_refresh_steps",
                                              "push_ramp_steps")) > 0):
            raise ValueError("Invalid Stubborn termination, sampling, or push-ramp parameters")
        if ppo := stubborn.get("ppo"):
            ids = ppo.get("robot_ids", [robot["id"] for robot in robots])
            if not ids or len(set(ids)) != len(ids) or not set(ids) <= {robot["id"] for robot in robots}:
                raise ValueError("PPO robot_ids must select distinct robots from the checkpoint layout")
            env_counts = {robot["num_envs"] for robot in robots if robot["id"] in ids}
            if len(env_counts) != 1 or any(n % workers for n in env_counts):
                raise ValueError("Shared PPO needs equal environment counts for every robot and worker")
            local_batch = next(iter(env_counts)) // workers * ppo["rollout_steps"]
            if (t["action_noise"] != 0 or stubborn.get("replay_unstable_fraction", 0.)
                    or min(ppo[k] for k in ("rollout_steps", "epochs", "minibatches",
                                                             "learning_rate", "exploration_std")) <= 0
                    or local_batch % ppo["minibatches"] or ppo.get("critic_warmup_updates", 0) < 0
                    or ppo.get("critic_learning_rate", ppo["learning_rate"]) <= 0):
                raise ValueError("Invalid rollout size, PPO optimizer, or duplicate action noise")
        if stubborn.get("online_episode_updates") and (workers != 1 or stubborn["bin_frames"] != 1):
            raise ValueError("Sequential per-frame episode sampling requires one worker and one frame per weight")
        if paper_dynamics and (not ppo or ppo.get("robot_ids") != ["roban"] or sim["backend"] != "mjwarp"
                               or sim.get("robustness") or sim.get("wrist_payload")):
            raise ValueError("The paper dynamics profile uses Roban's native MJWarp PPO contacts")
        if (push := stubborn.get("getup_push")) is not None:
            if not paper_dynamics or not stubborn.get("online_episode_updates"):
                raise ValueError("Get-up pushes require the Stubborn paper PPO profile")
            validate_getup_push(push)
    if d.get("enabled", True):
        if d["optimizer"] != "adam":
            raise ValueError("Expected Adam for D")
        style_clip = d.get("style_logit_clip")
        if d["style_weight"] < 0 or (style_clip is not None and style_clip <= 0):
            raise ValueError("Style weight must be nonnegative and the optional style bound positive")
    party = cfg.get("partymimic")
    if party:
        if not data.get("partymimic_sampling") or t.get("obs_err") != "kp" or t.get("root_tracking"):
            raise ValueError("The benchmark recipe needs PartyMimic sampling and its keypoint observation layout")
        if d.get("enabled", True) or not 0 <= party["alloc_lambda"] <= 1:
            raise ValueError("The benchmark recipe uses the analytic reward and a valid Cover allocation share")
        if party["v_gcons"] and t["imagination_steps"] < 2:
            raise ValueError("Value-gradient consistency needs an intermediate imagined state")
        if not 0 <= w.get("wm_mirror", 0) <= 1 or not 0 <= sim.get("payload_p0", 0.25) <= 1:
            raise ValueError("Mirror and no-payload probabilities must be between zero and one")
