"""Shared recurrent utilities, monotonic mixing, and decentralized controllers."""

from random import Random

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class AgentNetwork(nn.Module):
    def __init__(self, observations: int, actions: int, roles: int, hidden: int,
                 previous_action: bool = True) -> None:
        super().__init__()
        self.actions = actions
        self.roles = roles
        self.hidden = hidden
        self.previous_action = previous_action
        self.encoder = nn.Linear(observations + roles + (actions if previous_action else 0), hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.output = nn.Linear(hidden, actions)

    def forward(self, obs: Tensor, previous: Tensor, role: Tensor,
                memory: Tensor) -> tuple[Tensor, Tensor]:
        features = [obs, F.one_hot(role, self.roles).to(obs.dtype)]
        if self.previous_action:
            encoded = F.one_hot(previous.clamp_min(0), self.actions).to(obs.dtype)
            features.append(encoded * (previous >= 0).unsqueeze(-1))
        encoded = F.relu(self.encoder(torch.cat(features, dim=-1)))
        memory = self.gru(encoded.reshape(-1, self.hidden), memory.reshape(-1, self.hidden))
        memory = memory.reshape(*obs.shape[:-1], self.hidden)
        return self.output(memory), memory


class MonotonicMixer(nn.Module):
    def __init__(self, state_size: int, roles: int, hidden: int, hyper: int) -> None:
        super().__init__()
        self.roles = roles
        self.hidden = hidden
        self.weight1 = nn.Sequential(nn.Linear(state_size, hyper), nn.ReLU(), nn.Linear(hyper, roles * hidden))
        self.weight2 = nn.Sequential(nn.Linear(state_size, hyper), nn.ReLU(), nn.Linear(hyper, hidden))
        self.bias1 = nn.Linear(state_size, hidden)
        self.value = nn.Sequential(nn.Linear(state_size, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def weights(self, state: Tensor) -> tuple[Tensor, Tensor]:
        return (
            self.weight1(state).abs().reshape(*state.shape[:-1], self.roles, self.hidden),
            self.weight2(state).abs().unsqueeze(-1),
        )

    def forward(self, utilities: Tensor, state: Tensor) -> Tensor:
        first, second = self.weights(state)
        hidden = F.elu(utilities.unsqueeze(-2) @ first + self.bias1(state).unsqueeze(-2))
        return (hidden @ second).squeeze(-2).squeeze(-1) + self.value(state).squeeze(-1)


def masked_argmax(values: Tensor, mask: Tensor) -> Tensor:
    if values.shape != mask.shape or mask.dtype != torch.bool or not mask.any(dim=-1).all():
        raise ValueError("Every utility row needs a matching mask with at least one legal action")
    if not torch.isfinite(values[mask]).all():
        raise FloatingPointError("Legal action utilities must be finite")
    return values.masked_fill(~mask, -torch.inf).argmax(dim=-1)


class LocalController:
    """One role's execution interface. Accepts no global state or mixer."""

    def __init__(self, network: AgentNetwork, role: int, seed: int) -> None:
        self.network = network
        self.role = role
        self.random = Random(seed)
        self.instance: str | None = None
        self.reset()

    def reset(self) -> None:
        self.memory = next(self.network.parameters()).new_zeros(1, self.network.hidden)
        self.previous = -1
        self.last_values: tuple[float, ...] = ()

    def restore_instance(self, instance: str, memory: Tensor | None = None, previous: int = -1) -> None:
        """Install local recurrent state after an externally authorized handoff.

        The shared network already supplies the policy weights. The default
        handoff starts with empty memory and no previous action.
        """
        self.instance = instance
        self.reset()
        if memory is not None:
            if (memory.shape != self.memory.shape or not torch.isfinite(memory).all()
                    or not -1 <= previous < self.network.actions):
                raise ValueError("Invalid local handoff state")
            self.memory = memory.detach().to(self.memory).clone()
            self.previous = previous

    @torch.no_grad()
    def select(self, observation: tuple[float, ...], mask: tuple[bool, ...], epsilon: float = 0) -> int:
        if not 0 <= epsilon <= 1:
            raise ValueError("Epsilon must be in [0, 1]")
        obs = self.memory.new_tensor([observation])
        device = obs.device
        values, self.memory = self.network(
            obs, torch.tensor([self.previous], device=device),
            torch.tensor([self.role], device=device), self.memory,
        )
        self.last_values = tuple(values[0].tolist())
        action = int(masked_argmax(values, torch.tensor([mask], dtype=torch.bool, device=device)).item())
        if epsilon and self.random.random() < epsilon:
            action = self.random.choice([index for index, valid in enumerate(mask) if valid])
        self.previous = action
        return action
