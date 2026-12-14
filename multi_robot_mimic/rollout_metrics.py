"""Normalized reward and return measured during simulator collection."""

import torch


class RolloutReturns:
    def __init__(self, num_envs, clip_end_by_frame, max_episode_steps, max_step_reward, *,
                 uni_episode_return=False, hold_reference=False, separate_immune=False):
        self.clip_end = clip_end_by_frame
        self.max_episode_steps = max_episode_steps
        self.max_step_reward = max_step_reward
        self.hold_reference = hold_reference
        self.episode_reward = torch.zeros(num_envs, device=clip_end_by_frame.device)
        self.episode_return_sum = self.episode_reward.new_zeros(())
        self.executed_episode_reward_sum = self.episode_reward.new_zeros(())
        self.step_reward_sum = self.episode_reward.new_zeros(())
        self.completed_episodes = self.episode_reward.new_zeros((), dtype=torch.long)
        self.transitions = 0
        self.step_episode_stats = [] if uni_episode_return else None
        self.immune_stats = self.episode_reward.new_zeros(2) if separate_immune else None

    @torch.no_grad()
    def add(self, transition):
        reward, frames, elapsed = (transition[k] for k in ("r", "f", "ep_step"))
        done = transition["terminated"] | transition["truncated"]
        self.episode_reward.add_(reward)
        # f and ep_step are from before stepping and before any reset.
        planned = (self.max_episode_steps if self.hold_reference else
                   (self.clip_end[frames] - frames + elapsed).clamp(1, self.max_episode_steps))
        normalized = self.episode_reward / (planned * self.max_step_reward)
        self.episode_return_sum.add_(torch.where(done, normalized, 0).sum())
        executed = self.episode_reward / ((elapsed + 1) * self.max_step_reward)
        executed_sum = torch.where(done, executed, 0).sum()
        done_count = done.sum()
        self.executed_episode_reward_sum.add_(executed_sum)
        self.completed_episodes.add_(done_count)
        if self.immune_stats is not None:
            immune_done = done & transition["immune"]
            self.immune_stats.add_(torch.stack((torch.where(immune_done, executed, 0).sum(), immune_done.sum())))
        if self.step_episode_stats is not None:
            self.step_episode_stats.append(torch.stack((executed_sum, done_count)))
        self.episode_reward.masked_fill_(done, 0)
        self.step_reward_sum.add_(reward.sum() / self.max_step_reward)
        self.transitions += reward.numel()

    def take_window(self):
        result = dict(normalized_episode_return_sum=float(self.episode_return_sum),
                      executed_episode_reward_sum=float(self.executed_episode_reward_sum),
                      normalized_sim_reward_sum=float(self.step_reward_sum),
                      completed_episodes=int(self.completed_episodes), transitions=self.transitions)
        if self.step_episode_stats is not None:
            result["step_episode_stats"] = (torch.stack(self.step_episode_stats).tolist()
                                            if self.step_episode_stats else [])
            self.step_episode_stats.clear()
        if self.immune_stats is not None:
            reward, count = self.immune_stats.tolist()
            result.update(immune_episode_reward_sum=reward, immune_completed_episodes=int(count))
            self.immune_stats.zero_()
        self.episode_return_sum.zero_()
        self.executed_episode_reward_sum.zero_()
        self.step_reward_sum.zero_()
        self.completed_episodes.zero_()
        self.transitions = 0
        return result


def summarize_returns(workers):
    episodes = sum(row["completed_episodes"] for row in workers)
    transitions = sum(row["transitions"] for row in workers)
    result = dict(completed_episodes=episodes, transitions=transitions,
                normalized_episode_return=(sum(r["normalized_episode_return_sum"] for r in workers) / episodes
                                           if episodes else None),
                executed_episode_reward=(sum(r["executed_episode_reward_sum"] for r in workers) / episodes
                                         if episodes else None),
                normalized_sim_reward=(sum(r["normalized_sim_reward_sum"] for r in workers) / transitions
                                       if transitions else None))
    if "step_episode_stats" in workers[0]:
        # Uni averages the per-step means over steps with a completed episode.
        # Combine ranks before taking each step's mean.
        step_means = []
        for rows in zip(*(row["step_episode_stats"] for row in workers), strict=True):
            reward_sum, count = map(sum, zip(*rows, strict=True))
            if count:
                step_means.append(reward_sum / count)
        result["uni_episode_return"] = sum(step_means) / len(step_means) if step_means else None
    if "immune_completed_episodes" in workers[0]:
        count = sum(row["immune_completed_episodes"] for row in workers)
        total = sum(row["immune_episode_reward_sum"] for row in workers)
        all_rewards = sum(row["executed_episode_reward_sum"] for row in workers)
        result["immune_episode_return"] = total / count if count else None
        result["nonimmune_episode_return"] = (all_rewards - total) / (episodes - count) if episodes > count else None
    return result
