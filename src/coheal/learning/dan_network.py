"""Simplified Dynamic Agent Network (DAN) utility network for the MATRA-adapted arm.

Adapted from Wu, Fu and Liu (2026), Computers & Industrial Engineering 219,
112177, Section 5.2: an environment-information encoder for the fixed part of
the local observation, an interaction encoder applied with SHARED weights to
each variable entity block, and dot-product attention (query from the
environment embedding, keys from the entity embeddings, Eqs. 40-42) that maps
the entity set to one fixed-length vector. The two embeddings are concatenated
and fed to the Q head.

Deviations, stated for the paper: the entities are the per-UAV report blocks of
this repo's local observation (energy, report age, own host), not neighbouring
agents in an MIoT network; a GRU is kept before the Q head so all learned arms
share the same recurrent, previous-action interface; sizes follow the MATRA
table (128-unit embeddings).
"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def entity_layout(observation_fields: tuple[str, ...]) -> tuple[list[int], list[list[int]]]:
    """Split observation indices into the fixed part and per-UAV entity blocks."""
    blocks: dict[str, list[int]] = {}
    fixed = []
    for index, field in enumerate(observation_fields):
        if field.startswith("node:"):
            blocks.setdefault(field.split(":")[1], []).append(index)
        else:
            fixed.append(index)
    entities = [indices for _, indices in sorted(blocks.items())]
    if not entities or len({len(item) for item in entities}) != 1:
        raise ValueError("Entity blocks must exist and share one width")
    return fixed, entities


class DANAgentNetwork(nn.Module):
    def __init__(self, observation_fields: tuple[str, ...], actions: int, roles: int,
                 hidden: int, previous_action: bool = True, embed: int = 128) -> None:
        super().__init__()
        fixed, entities = entity_layout(observation_fields)
        self.register_buffer("fixed_index", torch.tensor(fixed, dtype=torch.long), persistent=False)
        self.register_buffer("entity_index", torch.tensor(entities, dtype=torch.long), persistent=False)
        self.actions, self.roles, self.hidden = actions, roles, hidden
        self.previous_action = previous_action
        self.embed = embed
        env_in = len(fixed) + roles + (actions if previous_action else 0)
        self.environment_encoder = nn.Linear(env_in, embed)
        self.interaction_encoder = nn.Linear(len(entities[0]), embed)   # f_i, shared over entities
        self.key = nn.Linear(embed, embed, bias=False)                  # W_k
        self.query = nn.Linear(embed, embed, bias=False)                # W_q
        self.combine = nn.Linear(2 * embed, hidden)
        self.gru = nn.GRUCell(hidden, hidden)
        self.output = nn.Linear(hidden, actions)

    def forward(self, obs: Tensor, previous: Tensor, role: Tensor,
                memory: Tensor) -> tuple[Tensor, Tensor]:
        parts = [obs.index_select(-1, self.fixed_index), F.one_hot(role, self.roles).to(obs.dtype)]
        if self.previous_action:
            encoded = F.one_hot(previous.clamp_min(0), self.actions).to(obs.dtype)
            parts.append(encoded * (previous >= 0).unsqueeze(-1))
        h = F.relu(self.environment_encoder(torch.cat(parts, dim=-1)))          # (..., embed)
        entities = obs[..., self.entity_index]                                   # (..., E, w)
        f = F.relu(self.interaction_encoder(entities))                           # (..., E, embed)
        scores = (self.key(f) @ self.query(h).unsqueeze(-1)).squeeze(-1) / math.sqrt(self.embed)
        weights = torch.softmax(scores, dim=-1)                                  # alpha (Eq. 41)
        v = (weights.unsqueeze(-1) * f).sum(dim=-2)                              # Eq. 40
        x = F.relu(self.combine(torch.cat([h, v], dim=-1)))
        memory = self.gru(x.reshape(-1, self.hidden), memory.reshape(-1, self.hidden))
        memory = memory.reshape(*obs.shape[:-1], self.hidden)
        return self.output(memory), memory
