"""Write the aggregated training metrics with PyTorch's SummaryWriter."""

SCALARS = {
    "wm_loss": "loss/world_model",
    "wm8": "world_model/final_window_step_loss",
    "d_loss": "loss/discriminator",
    "d_bce": "discriminator/bce",
    "d_gp": "discriminator/gradient_penalty",
    "d_pair": "discriminator/phase_pair_loss",
    "pi_loss": "loss/actor",
    "pi_grad_norm": "actor/grad_norm",
    "policy_lr": "actor/learning_rate",
    "actor_updates_skipped": "actor/skipped_updates",
    "imagination_waiting_for_robots": "imagination/waiting_for_robots",
    "sil_loss": "actor/self_imitation_loss",
    "sil_positive_fraction": "actor/self_imitation_positive_fraction",
    "value_gradient_error": "value/gradient_relative_error",
    "value_gradient_cosine": "value/gradient_cosine",
    "v_loss": "loss/value",
    "imagined_reward": "imagination/reward",
    "imagined_survival": "imagination/survival",
    "imagination_robots": "imagination/robots",
    "value_bootstrap_raw": "value/bootstrap_raw",
    "value_bootstrap": "value/bootstrap",
    "value_bootstrap_clipped": "value/bootstrap_clipped_fraction",
    "value_saturation": "value/raw_saturation_fraction_ema",
    "wm_updates_skipped": "world_model/skipped_updates",
    "value_updates_skipped": "value/skipped_updates",
    "wm_guard_loss_ema": "world_model/guard_loss_ema",
    "value_guard_loss_ema": "value/guard_loss_ema",
    "seed_shards_seen": "dataset/seed_shards_seen",
    "seed_batch": "dataset/seed_batch",
    "seed_pass": "dataset/seed_pass",
    "lr": "optimizer/learning_rate",
    "elapsed_seconds": "timing/elapsed_seconds",
    "policy_warmup_remaining": "collection/policy_warmup_remaining",
    "action_noise_std": "collection/action_noise_std",
    "collect_det_frac": "collection/deterministic_action_fraction",
    "clean_action_record": "collection/clean_action_record",
    "observation_normalization_noisy": "collection/normalization_includes_observation_noise",
    "imagination_observation_noise": "collection/imagination_observation_noise",
}


def log_scalars(writer, report):
    step = report["iteration"]
    for key, tag in SCALARS.items():
        if key in report:
            writer.add_scalar(tag, report[key], step)
    for key, value in report.items():
        if key.startswith(("wm/", "imag/", "ppo/")):
            writer.add_scalar(key, value, step)
    for robot, row in report["robots"].items():
        if "clip_start_coverage" in row:
            writer.add_scalar(f"dataset/{robot}/clip_start_coverage", row["clip_start_coverage"], step)
        if "reset_sampler" in row:
            priority = row["reset_sampler"]["max_probability_over_uniform"]
            writer.add_scalar(f"dataset/{robot}/reset_priority_over_uniform", priority, step)
            if "priority_clusters" in row["reset_sampler"]:
                writer.add_scalar(f"dataset/{robot}/priority_clusters", row["reset_sampler"]["priority_clusters"], step)
        for key in ("last_step_base_reward", "sim_transitions", "lying_ratio", "terminated", "truncated"):
            writer.add_scalar(f"robot/{robot}/{key}", row[key], step)
        if "training_pushes" in row:
            for key in ("training_pushes", "getup_trials", "getup_successes"):
                writer.add_scalar(f"recovery/{robot}/{key}", row[key], step)
            if row["getup_trials"]:
                writer.add_scalar(f"recovery/{robot}/getup_success_rate",
                                  row["getup_successes"] / row["getup_trials"], step)
        rollout = row.get("rollout", {})
        if "stubborn" in row:
            for key, value in row["stubborn"].items():
                writer.add_scalar(f"recovery/{robot}/{key}", value, step)
        if "getup" in row:
            for key, value in row["getup"].items():
                writer.add_scalar(f"getup/{robot}/{key}", value, step)
        for key in ("normalized_episode_return", "normalized_sim_reward", "uni_episode_return",
                    "nonimmune_episode_return", "immune_episode_return"):
            if rollout.get(key) is not None:
                writer.add_scalar(f"train/{robot}/{key}", rollout[key], step)
    for worker in report["workers"]:
        if "peak_torch_vram_mib" in worker:
            writer.add_scalar(f"gpu/rank_{worker['rank']}/peak_reserved_mib", worker["peak_torch_vram_mib"], step)
        for stage, timing in worker["phases"].items():
            writer.add_scalar(f"timing/rank_{worker['rank']}/{stage}_mean_ms", timing["mean_ms"], step)
    writer.flush()
