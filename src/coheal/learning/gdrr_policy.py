"""GDRR-inspired centralized controller (Li et al. 2025, J. Big Data 12:226), ADAPTED.

What is kept from GDRR:
  * ONE central controller decides for the whole team (no per-agent policies);
  * a two-level (hierarchical) policy: the upper level chooses the repair target
    -- here the executing recovery agent, or wait -- and the lower level chooses
    the repair mode for it (route / relay / reassign);
  * PPO training with GDRR's published settings (Adam 3e-4, gamma 0.99, clip 0.2,
    batch 128 decisions, 128/64 hidden units).
What is simplified (stated in the paper):
  * the multi-scale graph-diffusion embedding is replaced by an MLP over the two
    agents' delivered local observations (the controller sees BOTH agents' views:
    more information than any decentralized arm, never less);
  * chain-importance pruning is degenerate here (one mission task) and omitted;
  * one command per decision (GDRR's upper level picks one target at a time);
  * feasibility masks follow GDRR's infrastructure view (``liveness``): the acting
    agent's own prerequisites are not checked.
The adaptation under test -- GDRR assumes its controller never fails:
  placement "immortal"  the paper's assumption: always alive, reaches every agent;
  placement "R1"        the controller runs inside the R1 recovery process: it is
                        down whenever that process or its host is down, and can only
                        command agents its host can reach. If a Seed rebuilds R1,
                        the controller comes back with it.
While the controller is down, every agent waits (executors only act on its orders).
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from coheal.learning.environment import ACTIONS, ROLES

PLACEMENTS = ("immortal", "R1", "replicated", "protected")
PROTECTED_NODE = "D4"        # separate controller process on R1's host; no 5-UAV fault touches it
FAILOVER_DELAY = 1.0         # seconds before the standby replica takes over (replicated)
MODES = len(ACTIONS) - 1            # route, relay, reassign
TARGETS = 1 + len(ROLES)            # wait, R1, R2
NEG = -1e9


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = .99
    gae_lambda: float = .95
    clip: float = .2
    batch_decisions: int = 128
    epochs: int = 4
    value_coefficient: float = .5
    entropy_coefficient: float = .01
    gradient_clip: float = .5
    hidden: int = 128
    hidden2: int = 64
    # Step 3b stabilisers (defaults = Step 3 behaviour).
    lr_decay: bool = False                 # linear decay of the learning rate to 0 over training
    entropy_final: float | None = None     # linear entropy-coefficient anneal to this value
    target_kl: float | None = None         # stop the epoch loop once approx KL > 1.5 x target
    minibatches: int = 1                   # minibatches per epoch
    value_clip: float | None = None        # PPO value-loss clipping


GDRR_CONFIG = PPOConfig()


class HierarchicalPolicy(nn.Module):
    def __init__(self, observation_size: int, config: PPOConfig = GDRR_CONFIG) -> None:
        super().__init__()
        self.input_size = len(ROLES) * observation_size + len(ROLES)
        self.trunk = nn.Sequential(nn.Linear(self.input_size, config.hidden), nn.Tanh(),
                                   nn.Linear(config.hidden, config.hidden2), nn.Tanh())
        self.upper = nn.Linear(config.hidden2, TARGETS)
        self.lower = nn.Linear(config.hidden2 + len(ROLES), MODES)
        self.value = nn.Linear(config.hidden2, 1)

    def forward(self, x: Tensor, upper_mask: Tensor, lower_masks: Tensor, target: Tensor):
        """Returns (upper logits, lower logits for ``target``, value). ``target`` 0 = wait."""
        hidden = self.trunk(x)
        upper = self.upper(hidden).masked_fill(~upper_mask, NEG)
        executor = (target - 1).clamp_min(0)
        lower = self.lower(torch.cat([hidden, F.one_hot(executor, len(ROLES)).to(x.dtype)], -1))
        chosen = lower_masks.gather(1, executor.view(-1, 1, 1).expand(-1, 1, MODES)).squeeze(1)
        chosen = chosen | (target == 0).unsqueeze(-1)   # unused row for "wait": keep it finite
        return upper, lower.masked_fill(~chosen, NEG), self.value(hidden).squeeze(-1)

    def lower_logits(self, x: Tensor, lower_masks: Tensor, target: Tensor) -> Tensor:
        return self.forward(x, torch.ones(x.shape[0], TARGETS, dtype=torch.bool), lower_masks, target)[1]


def process_alive(state, role: str) -> bool:
    home = state.instances[role]
    return home.role.enabled and state.network.is_operational(home.role.host)


def _reach_from(state, host: str) -> tuple[bool, ...]:
    network = state.network
    return tuple(network.is_operational(state.instances[role].role.host)
                 and (state.instances[role].role.host == host
                      or network.reachable(host, state.instances[role].role.host)) for role in ROLES)


def controller_status(env, placement: str, home: str | None = None) -> tuple[bool, tuple[bool, ...]]:
    """Simulator truth used ONLY to enforce physics (a dead controller cannot act,
    an unreachable agent cannot be commanded); it is never an input to the policy.
    ``home`` (replicated only) is the role whose process currently hosts the controller."""
    if placement not in PLACEMENTS:
        raise ValueError("Unknown controller placement")
    if placement == "immortal":
        return True, (True,) * len(ROLES)
    state = env.get_global_state(include_history=False)["snapshot"]
    if placement == "protected":
        return True, _reach_from(state, PROTECTED_NODE)
    role = home if placement == "replicated" else placement
    if role is None or not process_alive(state, role):
        return False, (False,) * len(ROLES)
    return True, _reach_from(state, state.instances[role].role.host)


def encode(observations: dict, masks: dict, reach: tuple[bool, ...]):
    """Controller input: each agent's delivered observation if reachable (else zeros) + reach flags."""
    parts = []
    for role, ok in zip(ROLES, reach):
        parts.extend(observations[role] if ok else (0.0,) * len(observations[role]))
    x = torch.tensor(parts + [float(ok) for ok in reach], dtype=torch.float32)
    lower = torch.tensor([[bool(ok and allowed) for allowed in masks[role][1:]]
                          for role, ok in zip(ROLES, reach)], dtype=torch.bool)
    upper = torch.tensor([True] + [bool(row.any()) for row in lower], dtype=torch.bool)
    return x, upper, lower


class CentralController:
    """Callable for ``play(method="central")``; optionally records PPO decisions."""

    def __init__(self, network: HierarchicalPolicy, placement: str, *, sample: bool = False,
                 generator: torch.Generator | None = None) -> None:
        self.network, self.placement, self.sample = network, placement, sample
        self.generator = generator
        self.decisions: list[dict] = []
        self.forced_steps = 0
        self.reset()

    def reset(self) -> None:
        self.decisions, self.forced_steps = [], 0
        self.active, self.down_since, self.failovers = "R1", None, 0   # replicated placement

    def status(self, env) -> tuple[bool, tuple[bool, ...]]:
        if self.placement != "replicated":
            return controller_status(env, self.placement)
        state = env.get_global_state(include_history=False)["snapshot"]
        time = env.get_global_state(include_history=False)["time"]
        if process_alive(state, self.active):
            self.down_since = None
            return controller_status(env, "replicated", self.active)
        if self.down_since is None:
            self.down_since = time
        other = ROLES[1 - ROLES.index(self.active)]
        if process_alive(state, other) and time - self.down_since >= FAILOVER_DELAY:
            self.active, self.down_since = other, None
            self.failovers += 1
            return controller_status(env, "replicated", self.active)
        return False, (False,) * len(ROLES)

    def __call__(self, observations: dict, masks: dict, env) -> dict[str, int]:
        alive, reach = self.status(env)
        joint = {role: 0 for role in ROLES}
        if not alive:
            self.forced_steps += 1
            return joint
        x, upper_mask, lower_masks = encode(observations, masks, reach)
        with torch.no_grad():
            upper, _, value = self.network(x[None], upper_mask[None], lower_masks[None],
                                           torch.zeros(1, dtype=torch.long))
            target = self._pick(upper[0])
            lower = self.network.lower_logits(x[None], lower_masks[None], torch.tensor([target]))[0]
            mode = self._pick(lower) if target else 0
            logp = F.log_softmax(upper[0], -1)[target] + (F.log_softmax(lower, -1)[mode] if target else 0)
        if target:
            joint[ROLES[target - 1]] = 1 + mode
        self.decisions.append({"x": x, "upper_mask": upper_mask, "lower_masks": lower_masks,
                               "target": target, "mode": mode, "logp": float(logp),
                               "value": float(value[0])})
        return joint

    def _pick(self, logits: Tensor) -> int:
        if self.sample:
            return int(torch.multinomial(F.softmax(logits, -1), 1, generator=self.generator))
        return int(logits.argmax())


def advantages(rewards: list[float], values: list[float], config: PPOConfig) -> tuple[list[float], list[float]]:
    """GAE over one episode; the horizon is a truncation, bootstrapped with value 0
    (the same fixed-horizon objective every arm optimizes)."""
    output, running = [0.0] * len(rewards), 0.0
    for index in reversed(range(len(rewards))):
        following = values[index + 1] if index + 1 < len(values) else 0.0
        delta = rewards[index] + config.gamma * following - values[index]
        running = delta + config.gamma * config.gae_lambda * running
        output[index] = running
    return output, [a + v for a, v in zip(output, values)]


def minibatch_indices(order: torch.Tensor, minibatches: int) -> list[torch.Tensor]:
    """Split a permutation into exactly min(minibatches, len(order)) non-empty parts whose sizes
    differ by at most one. Step 3b fix (2026-11-28): the earlier split used a fixed size
    len // minibatches and gave the leftover samples (e.g. 2 of 518) their own extra gradient step.
    With minibatches = 1 the result is the whole permutation, exactly as before."""
    return [part for part in torch.tensor_split(order, minibatches) if len(part)]


class PPO:
    def __init__(self, network: HierarchicalPolicy, config: PPOConfig = GDRR_CONFIG,
                 generator: torch.Generator | None = None) -> None:
        self.network, self.config = network, config
        self.optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
        self.updates = 0
        self.samples = 0
        self.generator = generator
        self.early_stops = 0

    def update(self, batch: list[dict], progress: float = 0.0) -> None:
        """``progress`` in [0, 1] = fraction of the training budget used (for decay/anneal)."""
        if self.config.minibatches > 1 or self.config.lr_decay or self.config.entropy_final is not None \
                or self.config.target_kl is not None or self.config.value_clip is not None:
            return self._stabilised_update(batch, progress)
        config = self.config
        self.samples += len(batch) * config.epochs   # each epoch is one full-batch gradient step
        x = torch.stack([d["x"] for d in batch])
        upper_mask = torch.stack([d["upper_mask"] for d in batch])
        lower_masks = torch.stack([d["lower_masks"] for d in batch])
        target = torch.tensor([d["target"] for d in batch])
        mode = torch.tensor([d["mode"] for d in batch])
        old = torch.tensor([d["logp"] for d in batch])
        adv = torch.tensor([d["advantage"] for d in batch])
        ret = torch.tensor([d["return"] for d in batch])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(batch) > 1 else adv
        acting = (target > 0).float()
        for _ in range(config.epochs):
            upper, lower, value = self.network(x, upper_mask, lower_masks, target)
            up_logp, low_logp = F.log_softmax(upper, -1), F.log_softmax(lower, -1)
            logp = up_logp.gather(1, target[:, None]).squeeze(1) + acting * low_logp.gather(1, mode[:, None]).squeeze(1)
            ratio = (logp - old).exp()
            policy = -torch.min(ratio * adv, ratio.clamp(1 - config.clip, 1 + config.clip) * adv).mean()
            entropy = (-(up_logp.exp() * up_logp).sum(-1) - acting * (low_logp.exp() * low_logp).sum(-1)).mean()
            loss = policy + config.value_coefficient * F.mse_loss(value, ret) - config.entropy_coefficient * entropy
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.network.parameters(), config.gradient_clip)
            self.optimizer.step()
            self.updates += 1

    def _stabilised_update(self, batch: list[dict], progress: float) -> None:
        """Step 3b PPO: optional lr decay, entropy anneal, KL early stop, minibatches, value clipping."""
        config = self.config
        if not 0 <= progress <= 1:
            raise ValueError("Progress must be in [0, 1]")
        for group in self.optimizer.param_groups:
            group["lr"] = config.learning_rate * ((1 - progress) if config.lr_decay else 1)
        entropy_coefficient = (config.entropy_coefficient if config.entropy_final is None else
                               config.entropy_coefficient + (config.entropy_final - config.entropy_coefficient) * progress)
        x = torch.stack([d["x"] for d in batch])
        upper_mask = torch.stack([d["upper_mask"] for d in batch])
        lower_masks = torch.stack([d["lower_masks"] for d in batch])
        target = torch.tensor([d["target"] for d in batch])
        mode = torch.tensor([d["mode"] for d in batch])
        old = torch.tensor([d["logp"] for d in batch])
        old_value = torch.tensor([d["value"] for d in batch])
        adv = torch.tensor([d["advantage"] for d in batch])
        ret = torch.tensor([d["return"] for d in batch])
        adv = (adv - adv.mean()) / (adv.std() + 1e-8) if len(batch) > 1 else adv
        acting = (target > 0).float()
        for _ in range(config.epochs):
            order = torch.randperm(len(batch), generator=self.generator)
            kls = []
            for index in minibatch_indices(order, config.minibatches):
                upper, lower, value = self.network(x[index], upper_mask[index], lower_masks[index], target[index])
                up_logp, low_logp = F.log_softmax(upper, -1), F.log_softmax(lower, -1)
                logp = (up_logp.gather(1, target[index, None]).squeeze(1)
                        + acting[index] * low_logp.gather(1, mode[index, None]).squeeze(1))
                ratio = (logp - old[index]).exp()
                a = adv[index]
                policy = -torch.min(ratio * a, ratio.clamp(1 - config.clip, 1 + config.clip) * a).mean()
                if config.value_clip is None:
                    value_loss = F.mse_loss(value, ret[index])
                else:
                    clipped = old_value[index] + (value - old_value[index]).clamp(-config.value_clip, config.value_clip)
                    value_loss = torch.max((value - ret[index]) ** 2, (clipped - ret[index]) ** 2).mean()
                entropy = (-(up_logp.exp() * up_logp).sum(-1)
                           - acting[index] * (low_logp.exp() * low_logp).sum(-1)).mean()
                loss = policy + config.value_coefficient * value_loss - entropy_coefficient * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), config.gradient_clip)
                self.optimizer.step()
                self.updates += 1
                self.samples += len(index)
                kls.append(float((old[index] - logp.detach()).mean()))
            if config.target_kl is not None and sum(kls) / len(kls) > 1.5 * config.target_kl:
                self.early_stops += 1
                break
