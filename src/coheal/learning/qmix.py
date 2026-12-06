"""CPU recurrent Double-Q QMIX learner."""

from copy import deepcopy
from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor
from torch.nn import functional as F

from coheal.learning.qmix_networks import AgentNetwork, MonotonicMixer, masked_argmax
from coheal.learning.replay import Batch


@dataclass(frozen=True)
class QMIXConfig:
    learning_rate: float = .001
    gamma: float = .99
    batch_size: int = 4
    replay_size: int = 128
    agent_hidden: int = 32
    mixer_hidden: int = 16
    hyper_hidden: int = 32
    target_interval: int = 10
    gradient_clip: float = 10
    epsilon_start: float = 1
    epsilon_end: float = .05
    epsilon_episodes: int = 48
    reference_interval: float = 1
    previous_action: bool = True
    target_tau: float | None = None
    loss: str = "huber"
    epsilon_decay: float | None = None

    def __post_init__(self) -> None:
        sizes = (self.batch_size, self.replay_size, self.agent_hidden, self.mixer_hidden,
                 self.hyper_hidden, self.target_interval, self.epsilon_episodes)
        if any(type(value) is not int or value < 1 for value in sizes) or self.batch_size > self.replay_size:
            raise ValueError("Invalid network, replay, batch, or schedule size")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("Invalid discount or epsilon range")
        if any(not isfinite(value) or value <= 0
               for value in (self.learning_rate, self.gradient_clip, self.reference_interval)):
            raise ValueError("Learning rate, clipping, and reference interval must be positive")
        if self.loss not in ("huber", "mse"):
            raise ValueError("Loss must be huber or mse")
        if self.target_tau is not None and not 0 < self.target_tau <= 1:
            raise ValueError("Soft-target tau must be in (0, 1]")
        if self.epsilon_decay is not None and not 0 < self.epsilon_decay <= 1:
            raise ValueError("Multiplicative epsilon decay must be in (0, 1]")

    def epsilon(self, episode: int) -> float:
        if self.epsilon_decay is not None:
            return max(self.epsilon_end, self.epsilon_start * self.epsilon_decay ** episode)
        fraction = min(episode / self.epsilon_episodes, 1)
        return self.epsilon_start + fraction * (self.epsilon_end - self.epsilon_start)


def unroll(network: AgentNetwork, batch: Batch) -> Tensor:
    batch_size, length, roles, _ = batch.observations.shape
    memory = batch.observations.new_zeros(batch_size, roles, network.hidden)
    role_ids = torch.arange(roles, device=memory.device).expand(batch_size, roles)
    empty_previous = torch.full_like(role_ids, -1)
    rows = []
    for index in range(length):
        reset = batch.resets[:, index]
        previous = empty_previous if index == 0 else batch.actions[:, index - 1]
        previous = torch.where(reset, empty_previous, previous)
        memory = memory.masked_fill(reset.unsqueeze(-1), 0)
        values, memory = network(batch.observations[:, index], previous, role_ids, memory)
        rows.append(values)
    return torch.stack(rows, dim=1)


def td_targets(batch: Batch, next_values: Tensor, gamma: float, reference_interval: float) -> Tensor:
    discount = gamma ** (batch.elapsed / reference_interval)
    return batch.rewards + discount * torch.where(batch.terminals, 0.0, next_values)


class QMIX:
    def __init__(self, observations: int, state_size: int, actions: int, roles: int, config: QMIXConfig,
                 agent: torch.nn.Module | None = None) -> None:
        """``agent`` optionally replaces the default recurrent utility network
        with any module exposing the same interface (used by MATRA-adapted)."""
        self.config = config
        self.agent = agent if agent is not None else AgentNetwork(
            observations, actions, roles, config.agent_hidden, config.previous_action)
        self.mixer = MonotonicMixer(state_size, roles, config.mixer_hidden, config.hyper_hidden)
        self.target_agent = deepcopy(self.agent).requires_grad_(False)
        self.target_mixer = deepcopy(self.mixer).requires_grad_(False)
        self.parameters = [*self.agent.parameters(), *self.mixer.parameters()]
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.learning_rate)
        self.updates = 0
        self.last_gradient_norm: float | None = None
        self.last_target_update: str | None = None

    def sync_targets(self) -> None:
        self.target_agent.load_state_dict(self.agent.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    @torch.no_grad()
    def update_targets(self) -> None:
        self.last_target_update = None
        if self.config.target_tau is not None:
            for online, target in ((self.agent, self.target_agent), (self.mixer, self.target_mixer)):
                for current, delayed in zip(online.parameters(), target.parameters()):
                    delayed.lerp_(current, self.config.target_tau)
            self.last_target_update = "soft"
        elif self.updates % self.config.target_interval == 0:
            self.sync_targets()
            self.last_target_update = "hard"

    @torch.no_grad()
    def next_joint_values(self, batch: Batch, online: Tensor) -> Tensor:
        best = masked_argmax(online[:, 1:], batch.masks[:, 1:])
        next_values = unroll(self.target_agent, batch)[:, 1:].gather(-1, best.unsqueeze(-1)).squeeze(-1)
        return self.target_mixer(next_values, batch.states[:, 1:])

    def train_batch(self, batch: Batch) -> float:
        online = unroll(self.agent, batch)
        chosen = online[:, :-1].gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        joint = self.mixer(chosen[batch.valid], batch.states[:, :-1][batch.valid])
        with torch.no_grad():
            central_next = self.next_joint_values(batch, online)
            targets = td_targets(batch, central_next, self.config.gamma, self.config.reference_interval)
        objective = F.mse_loss if self.config.loss == "mse" else F.smooth_l1_loss
        loss = objective(joint, targets[batch.valid])
        if not torch.isfinite(loss):
            raise FloatingPointError("QMIX TD loss is not finite")
        self.optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.config.gradient_clip, error_if_nonfinite=True)
        self.last_gradient_norm = float(norm)
        self.optimizer.step()
        self.updates += 1
        self.update_targets()
        return float(loss.detach())
