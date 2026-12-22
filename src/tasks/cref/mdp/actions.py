from __future__ import annotations

from dataclasses import dataclass

import torch

from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg


@dataclass(kw_only=True)
class FixedJointPositionActionCfg(ActionTermCfg):
  """Hold selected actuated joints at their default positions without policy input."""

  actuator_names: tuple[str, ...] | list[str]

  def build(self, env):
    return FixedJointPositionAction(self, env)


class FixedJointPositionAction(ActionTerm):
  """A zero-dimensional action term that writes default joint position targets."""

  cfg: FixedJointPositionActionCfg

  def __init__(self, cfg: FixedJointPositionActionCfg, env):
    super().__init__(cfg=cfg, env=env)
    joint_ids, joint_names = self._entity.find_joints_by_actuator_names(
      cfg.actuator_names
    )
    self._target_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
    self._target_names = tuple(joint_names)
    self._raw_action = torch.zeros((self.num_envs, 0), device=self.device)
    self._target = self._entity.data.default_joint_pos[:, self._target_ids].clone()

  @property
  def action_dim(self) -> int:
    return 0

  @property
  def raw_action(self) -> torch.Tensor:
    return self._raw_action

  @property
  def target_names(self) -> tuple[str, ...]:
    return self._target_names

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_action = actions

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self._target[env_ids] = self._entity.data.default_joint_pos[env_ids][
      :, self._target_ids
    ]

  def apply_actions(self) -> None:
    encoder_bias = self._entity.data.encoder_bias[:, self._target_ids]
    self._entity.set_joint_position_target(
      self._target - encoder_bias, joint_ids=self._target_ids
    )


@dataclass(kw_only=True)
class LimitedJointPositionActionCfg(JointPositionActionCfg):
  def build(self, env):
    return LimitedJointPositionAction(self, env)


class LimitedJointPositionAction(JointPositionAction):
  """Bound the requested position, including encoder bias, before actuation."""

  def process_actions(self, actions):
    super().process_actions(actions)
    data = self._entity.data
    limits = data.soft_joint_pos_limits[:, self._target_ids]
    bias = data.encoder_bias[:, self._target_ids]
    requested = self._processed_actions - bias
    bounded = requested.clamp(limits[..., 0], limits[..., 1])
    self.target_excess = (requested - bounded).square().sum(-1)
    # Parent apply_actions subtracts the encoder bias at every physics substep.
    self._processed_actions = bounded + bias


def joint_target_excess(env):
  return env.action_manager.get_term("joint_pos").target_excess
