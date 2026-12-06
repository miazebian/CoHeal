"""Episode replay with aligned current/next frames and explicit padding."""

from collections import deque
from dataclasses import dataclass
from math import isfinite
from random import Random

import torch
from torch import Tensor


@dataclass(frozen=True)
class Frame:
    observations: tuple[tuple[float, ...], ...]
    state: tuple[float, ...]
    masks: tuple[tuple[bool, ...], ...]
    resets: tuple[bool, ...]


@dataclass(frozen=True)
class Transition:
    actions: tuple[int, ...]
    reward: float
    elapsed: float
    terminal: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class Episode:
    frames: tuple[Frame, ...]
    transitions: tuple[Transition, ...]
    label: str | None = None

    def __post_init__(self) -> None:
        if not self.transitions or len(self.frames) != len(self.transitions) + 1:
            raise ValueError("An episode needs one more frame than transitions")
        if not all(self.frames[0].resets):
            raise ValueError("An episode must start with cleared role memories")
        for index, (frame, step) in enumerate(zip(self.frames, self.transitions)):
            if (not isfinite(step.elapsed) or step.elapsed <= 0 or not isfinite(step.reward)
                    or (step.terminal and step.truncated)
                    or ((step.terminal or step.truncated) and index != len(self.transitions) - 1)):
                raise ValueError("Invalid transition time, reward, or end flag")
            if (len(step.actions) != len(frame.masks) or any(
                not 0 <= action < len(mask) or not mask[action]
                for action, mask in zip(step.actions, frame.masks)
            )):
                raise ValueError("Replay actions must pass their recorded local masks")


@dataclass(frozen=True)
class Batch:
    observations: Tensor
    states: Tensor
    masks: Tensor
    resets: Tensor
    actions: Tensor
    rewards: Tensor
    elapsed: Tensor
    terminals: Tensor
    truncations: Tensor
    valid: Tensor


def collate(episodes: tuple[Episode, ...]) -> Batch:
    if not episodes:
        raise ValueError("Cannot collate an empty replay sample")
    length = max(len(ep.transitions) for ep in episodes)
    exemplar = episodes[0].frames[0]
    roles = len(exemplar.observations)
    padded_frame = Frame(
        tuple(tuple(0.0 for _ in obs) for obs in exemplar.observations),
        tuple(0.0 for _ in exemplar.state),
        tuple((True, *(False for _ in mask[1:])) for mask in exemplar.masks),
        (True,) * roles,
    )
    frames = [ep.frames + (padded_frame,) * (length - len(ep.transitions)) for ep in episodes]
    steps = [ep.transitions + (Transition((0,) * roles, 0, 1, True),) *
             (length - len(ep.transitions)) for ep in episodes]
    return Batch(
        torch.tensor([[frame.observations for frame in row] for row in frames], dtype=torch.float32),
        torch.tensor([[frame.state for frame in row] for row in frames], dtype=torch.float32),
        torch.tensor([[frame.masks for frame in row] for row in frames], dtype=torch.bool),
        torch.tensor([[frame.resets for frame in row] for row in frames], dtype=torch.bool),
        torch.tensor([[step.actions for step in row] for row in steps], dtype=torch.long),
        torch.tensor([[step.reward for step in row] for row in steps], dtype=torch.float32),
        torch.tensor([[step.elapsed for step in row] for row in steps], dtype=torch.float32),
        torch.tensor([[step.terminal for step in row] for row in steps], dtype=torch.bool),
        torch.tensor([[step.truncated for step in row] for row in steps], dtype=torch.bool),
        torch.tensor([[i < len(ep.transitions) for i in range(length)] for ep in episodes], dtype=torch.bool),
    )


class EpisodeReplay:
    def __init__(self, capacity: int, seed: int) -> None:
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self._episodes: deque[Episode] = deque(maxlen=capacity)
        self._random = Random(seed)
        self.last_sample_labels: tuple[str | None, ...] = ()

    def __len__(self) -> int:
        return len(self._episodes)

    def append(self, episode: Episode) -> None:
        self._episodes.append(episode)

    def sample(self, count: int) -> Batch:
        sample = tuple(self._random.sample(list(self._episodes), count))
        self.last_sample_labels = tuple(episode.label for episode in sample)
        return collate(sample)
