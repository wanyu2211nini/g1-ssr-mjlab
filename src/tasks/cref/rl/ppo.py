from __future__ import annotations

import torch
import torch.nn as nn
from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models import MLPModel


class SSRCritic(MLPModel):
  """Separate value networks for locomotion, support, and style."""
  def __init__(self, obs, obs_groups, obs_set, output_dim, **kwargs):
    super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
    self.support = MLPModel(obs, obs_groups, obs_set, output_dim, **kwargs).mlp
    self.style = MLPModel(obs, obs_groups, obs_set, output_dim, **kwargs).mlp

  def forward(self, obs, masks=None, hidden_state=None, stochastic_output=False):
    from rsl_rl.utils import unpad_trajectories
    if masks is not None:
      obs = unpad_trajectories(obs, masks)
    latent = self.get_latent(obs)
    return torch.cat((self.mlp(latent), self.support(latent), self.style(latent)), -1)



class CReFPPO(PPO):
  """PPO with the CReF auxiliary base-velocity estimator loss."""

  def __init__(
    self,
    *args,
    velocity_estimator_loss_coef: float = 0.05,
    **kwargs,
  ) -> None:
    super().__init__(*args, **kwargs)
    self.velocity_estimator_loss_coef = velocity_estimator_loss_coef

    for name in ("values", "returns", "rewards"):
      buf = getattr(self.storage, name)
      setattr(self.storage, name, buf.expand(-1, -1, 3).clone())

  def process_env_step(self, obs, rewards, dones, extras):
    # RSL-RL flattens scalar rewards in add_transition. Retain its observation,
    # reset and hidden-state handling, then replace the broadcast scalar.
    step = self.storage.step
    if "time_outs" in extras:
      rewards = rewards + self.gamma * self.transition.values * extras["time_outs"][:, None]
    super().process_env_step(obs, rewards.sum(-1), dones, {})
    self.storage.rewards[step].copy_(rewards)

  def compute_returns(self, obs):
    super().compute_returns(obs)
    adv = self.storage.returns - self.storage.values
    adv = adv.sum(-1, keepdim=True)
    if not self.normalize_advantage_per_mini_batch:
      adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    self.storage.advantages = adv

  def act(self, obs):
    """Sample rollout actions without building a policy-gradient graph."""
    with torch.no_grad():
      self.transition.hidden_states = (
        self.actor.get_hidden_state(),
        self.critic.get_hidden_state(),
      )
      self.transition.actions = self.actor(obs, stochastic_output=True).detach()
      self.transition.values = self.critic(obs).detach()
      self.transition.actions_log_prob = self.actor.get_output_log_prob(
        self.transition.actions
      ).detach()
      self.transition.distribution_params = tuple(
        p.detach() for p in self.actor.output_distribution_params
      )
    self.transition.observations = obs
    return self.transition.actions

  def update(self) -> dict[str, float]:
    mean_value_loss = 0.0
    mean_surrogate_loss = 0.0
    mean_entropy = 0.0
    mean_velocity_estimator_loss = 0.0
    mean_rnd_loss = 0.0 if self.rnd else None
    mean_symmetry_loss = 0.0 if self.symmetry else None

    if self.actor.is_recurrent or self.critic.is_recurrent:
      generator = self.storage.recurrent_mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )
    else:
      generator = self.storage.mini_batch_generator(
        self.num_mini_batches, self.num_learning_epochs
      )

    for batch in generator:
      original_batch_size = batch.observations.batch_size[0]

      if self.normalize_advantage_per_mini_batch:
        with torch.no_grad():
          batch.advantages = (batch.advantages - batch.advantages.mean()) / (
            batch.advantages.std() + 1e-8
          )

      if self.symmetry and self.symmetry["use_data_augmentation"]:
        data_augmentation_func = self.symmetry["data_augmentation_func"]
        batch.observations, batch.actions = data_augmentation_func(
          env=self.symmetry["_env"],
          obs=batch.observations,
          actions=batch.actions,
        )
        num_aug = int(batch.observations.batch_size[0] / original_batch_size)
        batch.old_actions_log_prob = batch.old_actions_log_prob.repeat(num_aug, 1)
        batch.values = batch.values.repeat(num_aug, 1)
        batch.advantages = batch.advantages.repeat(num_aug, 1)
        batch.returns = batch.returns.repeat(num_aug, 1)

      _, velocity_estimator_loss = self.actor(
        batch.observations,
        masks=batch.masks,
        hidden_state=batch.hidden_states[0],
        stochastic_output=True,
        return_auxiliary_loss=True,
      )
      actions = torch.cat((batch.actions, self.actor.mirror_actions(batch.actions)), 0)
      actions_log_prob = self.actor.get_output_log_prob(actions)
      original_batch_size = batch.actions.shape[0]
      values = self.critic(
        batch.observations, masks=batch.masks, hidden_state=batch.hidden_states[1]
      )
      mirrored = batch.observations.select("critic")
      mirrored["critic"] = self.actor.mirror_critic(mirrored["critic"])
      values = torch.cat((values, self.critic(mirrored, masks=batch.masks)), 0)
      for key in ("old_actions_log_prob", "advantages", "values", "returns"):
        value = getattr(batch, key)
        setattr(batch, key, torch.cat((value, value), 0))
      distribution_params = tuple(
        p[:original_batch_size] for p in self.actor.output_distribution_params
      )
      entropy = self.actor.output_entropy[:original_batch_size]

      if self.desired_kl is not None and self.schedule == "adaptive":
        with torch.inference_mode():
          kl = self.actor.get_kl_divergence(
            batch.old_distribution_params, distribution_params
          )
          kl_mean = torch.mean(kl)

          if self.is_multi_gpu:
            torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
            kl_mean /= self.gpu_world_size

          if self.gpu_global_rank == 0:
            if kl_mean > self.desired_kl * 2.0:
              self.learning_rate = max(1e-5, self.learning_rate / 1.5)
            elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
              self.learning_rate = min(1e-2, self.learning_rate * 1.5)

          if self.is_multi_gpu:
            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
            torch.distributed.broadcast(lr_tensor, src=0)
            self.learning_rate = lr_tensor.item()

          for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.learning_rate

      ratio = torch.exp(actions_log_prob - torch.squeeze(batch.old_actions_log_prob))
      surrogate = -torch.squeeze(batch.advantages) * ratio
      surrogate_clipped = -torch.squeeze(batch.advantages) * torch.clamp(
        ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
      )
      surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

      if self.use_clipped_value_loss:
        value_clipped = batch.values + (values - batch.values).clamp(
          -self.clip_param, self.clip_param
        )
        value_losses = (values - batch.returns).pow(2)
        value_losses_clipped = (value_clipped - batch.returns).pow(2)
        value_loss = torch.max(value_losses, value_losses_clipped).mean()
      else:
        value_loss = (batch.returns - values).pow(2).mean()

      loss = (
        surrogate_loss
        + self.value_loss_coef * value_loss
        - self.entropy_coef * entropy.mean()
        + self.velocity_estimator_loss_coef * velocity_estimator_loss
      )

      if self.symmetry:
        if not self.symmetry["use_data_augmentation"]:
          data_augmentation_func = self.symmetry["data_augmentation_func"]
          batch.observations, _ = data_augmentation_func(
            obs=batch.observations, actions=None, env=self.symmetry["_env"]
          )

        mean_actions = self.actor(batch.observations.detach().clone())
        action_mean_orig = mean_actions[:original_batch_size]
        _, actions_mean_symm = data_augmentation_func(
          obs=None, actions=action_mean_orig, env=self.symmetry["_env"]
        )

        mse_loss = torch.nn.MSELoss()
        symmetry_loss = mse_loss(
          mean_actions[original_batch_size:],
          actions_mean_symm.detach()[original_batch_size:],
        )
        if self.symmetry["use_mirror_loss"]:
          loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
        else:
          symmetry_loss = symmetry_loss.detach()

      if self.rnd:
        with torch.no_grad():
          rnd_state = self.rnd.get_rnd_state(batch.observations[:original_batch_size])
          rnd_state = self.rnd.state_normalizer(rnd_state)
        predicted_embedding = self.rnd.predictor(rnd_state)
        target_embedding = self.rnd.target(rnd_state).detach()
        mseloss = torch.nn.MSELoss()
        rnd_loss = mseloss(predicted_embedding, target_embedding)

      self.optimizer.zero_grad()
      loss.backward()
      if self.rnd:
        self.rnd_optimizer.zero_grad()
        rnd_loss.backward()

      if self.is_multi_gpu:
        self.reduce_parameters()

      nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
      nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
      self.optimizer.step()
      if self.rnd_optimizer:
        self.rnd_optimizer.step()

      mean_value_loss += value_loss.item()
      mean_surrogate_loss += surrogate_loss.item()
      mean_entropy += entropy.mean().item()
      mean_velocity_estimator_loss += velocity_estimator_loss.item()
      if mean_rnd_loss is not None:
        mean_rnd_loss += rnd_loss.item()
      if mean_symmetry_loss is not None:
        mean_symmetry_loss += symmetry_loss.item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    mean_velocity_estimator_loss /= num_updates
    if mean_rnd_loss is not None:
      mean_rnd_loss /= num_updates
    if mean_symmetry_loss is not None:
      mean_symmetry_loss /= num_updates

    self.storage.clear()

    loss_dict = {
      "value": mean_value_loss,
      "surrogate": mean_surrogate_loss,
      "entropy": mean_entropy,
      "velocity_estimator": mean_velocity_estimator_loss,
    }
    if self.rnd:
      loss_dict["rnd"] = mean_rnd_loss
    if self.symmetry:
      loss_dict["symmetry"] = mean_symmetry_loss
    return loss_dict
