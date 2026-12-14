"""RSL-RL PPO with the 76k shared Actor and Value on real SEED rollouts."""
import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch import nn
from torch.distributions import Normal

from .geometry import unflatten_state


class FeedForward(nn.Module):
    is_recurrent = False

    def __init__(self, model):
        super().__init__()
        self.model = model

    def get_hidden_state(self):
        return None

    def reset(self, dones=None, hidden_state=None):
        pass

    def update_normalization(self, obs):
        # The warm-start statistics stay fixed from rollout through all PPO epochs.
        pass


class GaussianPolicy(FeedForward):
    def __init__(self, policy, std):
        super().__init__(policy)
        self.std = std

    def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
        mean = self.model(obs["history"], obs["goal"], obs["morph"], obs["mask"], obs["robot"])
        self.valid = obs["mask"]
        self.distribution = Normal(mean, self.std, validate_args=False)
        return self.distribution.sample() * self.valid if stochastic_output else mean

    @property
    def output_distribution_params(self):
        return self.distribution.mean, self.distribution.scale

    @property
    def output_entropy(self):
        return (self.distribution.entropy() * self.valid).sum(-1)

    def get_output_log_prob(self, actions):
        return (self.distribution.log_prob(actions) * self.valid).sum(-1)


class PhysicalCritic(FeedForward):
    def forward(self, obs, masks=None, hidden_state=None):
        return self.model(obs["critic"], obs["critic_mask"], obs["robot"]).unsqueeze(-1)


class BalancedRolloutStorage(RolloutStorage):
    """Give each robot the same weight in every feed-forward PPO update."""

    def __init__(self, count, steps, obs, joints, device, *, robots):
        super().__init__("rl", count, steps, obs, [joints], device=device)
        self.robots = robots

    def mini_batch_generator(self, num_mini_batches, num_epochs=8):
        by_body = torch.arange(self.num_envs * self.num_transitions_per_env, device=self.device).reshape(
            self.num_transitions_per_env, self.robots, -1).transpose(0, 1).flatten(1)
        observations = self.observations.flatten(0, 1)
        fields = {name: value.flatten(0, 1) for name, value in (
            ("actions", self.actions), ("values", self.values), ("advantages", self.advantages),
            ("returns", self.returns), ("old_actions_log_prob", self.actions_log_prob))}
        distribution = tuple(p.flatten(0, 1) for p in self.distribution_params)
        for _ in range(num_epochs):
            shuffled = [body[torch.randperm(len(body), device=self.device)] for body in by_body]
            for batch in torch.stack(shuffled).chunk(num_mini_batches, dim=1):
                at = batch.flatten()
                yield self.Batch(observations=observations[at],
                                 old_distribution_params=tuple(p[at] for p in distribution),
                                 **{name: value[at] for name, value in fields.items()})


class StubbornPPO:
    def __init__(self, learner, settings):
        self.learner = learner
        self.settings = settings
        self.observations = None
        self.count = sum(body.env.n for body in learner.bodies)
        self.env_counts = [body.env.n for body in learner.bodies]
        self.algorithm = None
        self.optimizer_state = None

    def initialize(self):
        lrn, cfg = self.learner, self.settings
        self.observations = self.observe()
        storage = BalancedRolloutStorage(self.count, cfg["rollout_steps"], self.observations, lrn.j,
                                         str(lrn.device), robots=len(lrn.bodies))
        distributed = dict(global_rank=lrn.rank, world_size=lrn.workers) if lrn.workers > 1 else None
        self.algorithm = PPO(
            GaussianPolicy(lrn.policy, cfg["exploration_std"]), PhysicalCritic(lrn.value), storage,
            num_learning_epochs=cfg["epochs"], num_mini_batches=cfg["minibatches"],
            learning_rate=cfg["learning_rate"], gamma=lrn.t["gamma"], lam=lrn.t["lambda_return"],
            entropy_coef=0.0, schedule="fixed", desired_kl=None, use_clipped_value_loss=False,
            device=str(lrn.device), multi_gpu_cfg=distributed,
        )
        if "critic_learning_rate" in cfg:
            optimizer = self.algorithm.optimizer
            optimizer.param_groups[0]["params"] = list(lrn.policy.parameters())
            optimizer.add_param_group({"params": lrn.value.parameters(), "lr": cfg["critic_learning_rate"]})
        if self.optimizer_state is not None:
            self.algorithm.optimizer.load_state_dict(self.optimizer_state)
            self.optimizer_state = None

    @torch.no_grad()
    def observe(self):
        lrn = self.learner
        batches = []
        for i, body in zip(lrn.active_robot_indices, lrn.bodies, strict=True):
            env, slots = body.env, body.slots
            if env.robustness:
                lrn.apply_collection_push(env)
            state = unflatten_state(env.state())
            sensor = body.observation(state, env.a_prev, env.xi, env.f, noisy=lrn.t["observation_noise"])
            sensor = sensor.unsqueeze(1)
            new_history = torch.cat((body.history[:, 1:], sensor), 1)
            body.history = torch.where((env.ep_step == 0)[:, None, None], sensor, new_history)
            goal = body.goals(env.f, lrn.ng)
            mask, morph = slots.mask.expand(env.n, -1), body.morph.expand(env.n, -1)
            critic, valid = lrn.value.features(slots.state(state), body.motion.ref_state(env.f), goal, morph, mask)
            batches.append(TensorDict({
                "history": body.history, "goal": goal, "morph": morph, "mask": mask,
                "robot": torch.full((env.n,), i, dtype=torch.long, device=lrn.device),
                "critic": critic, "critic_mask": valid,
            }, batch_size=[env.n]))
        return torch.cat(batches)

    def update(self):
        lrn = self.learner
        if self.algorithm is None:
            self.initialize()
        with lrn.timer.stage("collect"), torch.no_grad():
            for _ in range(self.settings["rollout_steps"]):
                sampled = self.algorithm.act(self.observations)
                rewards, dones = [], []
                for body, action in zip(lrn.bodies, sampled.split(self.env_counts), strict=True):
                    row = body.env.step(body.slots.unpack(action))
                    body.rollout_returns.add(row)
                    body.last_reward = row["r"].mean()
                    body.terminated.add_(row["terminated"].sum())
                    body.truncated.add_(row["truncated"].sum())
                    rewards.append(row["r"])
                    dones.append(row["terminated"] | row["truncated"])
                self.observations = self.observe()
                self.algorithm.process_env_step(self.observations, torch.cat(rewards), torch.cat(dones), {})
            self.algorithm.compute_returns(self.observations)
        warmup = self.settings.get("critic_warmup_updates", 0)
        start = (lrn.sim.get("robustness") or {}).get("start_iteration", 0)
        freeze_actor = warmup > 0 and lrn.iteration < start + warmup
        with lrn.timer.stage("ppo"):
            if freeze_actor:
                lrn.policy.requires_grad_(False)
            try:
                metrics = self.algorithm.update()
            finally:
                if freeze_actor:
                    lrn.policy.requires_grad_(True)
            if not freeze_actor:
                lrn.ema.update_parameters(lrn.policy)
                lrn.joint_updates += 1
        lrn.value_updates += self.settings["epochs"] * self.settings["minibatches"]
        metrics["policy_frozen"] = float(freeze_actor)
        result = {tag: torch.as_tensor(metrics[name], device=lrn.device) for tag, name in (
            ("pi_loss", "surrogate"), ("v_loss", "value"), ("ppo/entropy", "entropy"),
            ("ppo/policy_frozen", "policy_frozen"))}
        for body in lrn.bodies:
            if body.env.paper_dynamics is not None:
                result[f"ppo/{body.spec.id}/undesired_contacts_per_env"] = (
                    body.env.paper_dynamics.contacts.float().mean())
            if body.env.getup_push is not None:
                pushes, downward = body.env.getup_push_counts.unbind()
                result[f"ppo/{body.spec.id}/getup_pushes"] = pushes.float()
                result[f"ppo/{body.spec.id}/getup_downward_pushes"] = downward.float()
                result[f"ppo/{body.spec.id}/simulation_invalid_resets"] = body.env.getup_push_invalid_states.float()
        return result
