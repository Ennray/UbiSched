"""PPO update retained from the verified TR019/TR020 research implementation.

Original per-agent PPO loss, raw GAE, Critic targets and entropy are retained.
The combined control is checked tensor-for-tensor against TR011 raw-GAE code.
"""
import torch
from torch import nn
from torch.distributions import Categorical

def clip_model_gradients(actor,critic,*,separate_clip):
    if separate_clip:
        nn.utils.clip_grad_norm_(list(actor.parameters()),0.5)
        nn.utils.clip_grad_norm_(list(critic.parameters()),0.5)
    else:
        nn.utils.clip_grad_norm_(list(actor.parameters())+list(critic.parameters()),0.5)


def update_advantage_mode(self, episodes, *, epochs=4, normalize=False,separate_clip=False):
    if normalize:raise ValueError('TR015 fixes raw GAE in both arms')
    if not episodes or epochs <= 0:
        raise ValueError("Need nonempty episodes and positive epochs")
    samples = []
    advantage_list = []
    return_list = []
    for episode in episodes:
        transitions = episode.transitions
        advantages = [0.0] * len(transitions)
        gae = 0.0
        next_value = episode.bootstrap_value
        for t in reversed(range(len(transitions))):
            step = transitions[t]
            delta = step.reward + self.gamma * next_value - step.old_value
            gae = delta + self.gamma * self.gae_lambda * gae
            advantages[t] = gae
            next_value = step.old_value
        samples.extend(transitions)
        advantage_list.extend(advantages)
        return_list.extend(
            advantages[t] + transitions[t].old_value for t in range(len(transitions))
        )
    observations = torch.stack([x.observations for x in samples])  # [T,N,D]
    global_states = torch.stack([x.global_state for x in samples])
    action_masks = torch.stack([x.masks for x in samples])
    actions = torch.stack([x.actions for x in samples])
    old_logprobs = torch.stack([x.old_logprobs for x in samples])
    advantages = torch.tensor(advantage_list, dtype=torch.float32)
    returns = torch.tensor(return_list, dtype=torch.float32)
    raw_advantages = advantages.clone()
    normalized = advantages.clone()
    if len(advantages) > 1:
        normalized = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    advantages = normalized if normalize else raw_advantages
    records = []
    index = 0
    for episode_index, episode in enumerate(episodes):
        for step_index, step in enumerate(episode.transitions):
            free = bool((step.masks.sum(-1) > 1).any())
            records.append({"episode_index": episode_index, "step_index": step_index,
                "has_actor_choice": free, "raw_advantage": float(raw_advantages[index]),
                "legacy_normalized_advantage": float(normalized[index]),
                "applied_advantage": float(advantages[index]),
                "reward": step.reward, "old_value": step.old_value,
                "critic_return": float(returns[index]),
                "positive_raw_flipped_negative": bool(raw_advantages[index] > 0 and normalized[index] < 0),
                "all_step_advantage_mean": float(raw_advantages.mean()),
                "all_step_advantage_std": float(raw_advantages.std(unbiased=False))})
            index += 1
    metrics = {}
    batched_actor_inputs = self._batch_actor_inputs(samples)
    for _ in range(epochs):
        logits = self._actor_logits(observations, batched_actor_inputs).masked_fill(~action_masks, -1e9)
        distribution = Categorical(logits=logits)
        logprobs = distribution.log_prob(actions)
        ratios = (logprobs - old_logprobs).exp()
        adv = advantages.unsqueeze(-1).expand_as(ratios)
        surrogate = torch.minimum(
            ratios * adv,
            ratios.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * adv,
        )
        actor_loss = -surrogate.mean()
        values = self.critic(global_states).squeeze(-1)
        critic_loss = (values - returns).square().mean()
        entropy = distribution.entropy().mean()
        loss = actor_loss + self.value_coef * critic_loss - self.entropy_coef * entropy
        self.optimizer.zero_grad()
        loss.backward()
        clip_model_gradients(self.actor,self.critic,separate_clip=separate_clip)
        self.optimizer.step()
        metrics = {
            "actor_loss": float(actor_loss.item()),
            "critic_loss": float(critic_loss.item()),
            "entropy": float(entropy.item()),
            "samples": len(samples),
        }
    return metrics, records
