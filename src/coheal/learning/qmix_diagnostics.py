"""Fixed-environment QMIX diagnostics, separate from held-out validation."""

from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch.nn.functional import cross_entropy

from coheal.learning.environment import ACTIONS, ROLES, RewardWeights
from coheal.learning.qmix import QMIX, QMIXConfig, td_targets, unroll
from coheal.learning.qmix_networks import masked_argmax
from coheal.learning.qmix_runner import central_features, evaluate, play, train
from coheal.learning.replay import EpisodeReplay, collate
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.learning_demo import LearningVariant
from coheal.scenarios.qmix_scenarios import Scenario
from coheal.simulation.timeline import Durations


def fixed_cases() -> dict[str, Scenario]:
    return {
        "one_step": Scenario("one_step", False, LearningVariant(
            horizon=1, route_active=True, durations=Durations(relay_reassignment=.5, service_configuration=0),
        )),
        "cooperative": Scenario("cooperative", False, LearningVariant(horizon=9)),
        "scarce": Scenario("scarce", False, LearningVariant(
            horizon=10, priced_routes=True, relay_energy=1, assignments=("R2",),
            durations=Durations(route_activation=.5),
        )),
    }


def one_step_outcomes(case: Scenario) -> dict:
    env = case.environment(resource_aware=True)
    masks = env.get_available_actions()
    return {ACTIONS[index]: {
        "reward": case.environment(resource_aware=True).step({"R1": index, "R2": 0})[1],
        "available": legal,
    } for index, legal in enumerate(masks["R1"]) if legal}


def audit_batch(learner: QMIX, episode) -> list[dict]:
    batch = collate((episode,))
    with torch.no_grad():
        online = unroll(learner.agent, batch)
        chosen = online[:, :-1].gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        mixed = learner.mixer(chosen, batch.states[:, :-1])
        next_q = learner.next_joint_values(batch, online)
        next_actions = masked_argmax(online[:, 1:], batch.masks[:, 1:])
        targets = td_targets(batch, next_q, learner.config.gamma, learner.config.reference_interval)
    return [{
        "step": index, "actions": transition.actions, "mask": episode.frames[index].masks,
        "next_mask": episode.frames[index + 1].masks, "resets": episode.frames[index].resets,
        "selected_utilities": chosen[0, index].tolist(), "mix": mixed[0, index].item(),
        "reward": transition.reward, "next_target_mix": next_q[0, index].item(),
        "online_next_actions": next_actions[0, index].tolist(),
        "td_target": targets[0, index].item(), "elapsed": transition.elapsed,
        "terminal": transition.terminal, "truncated": transition.truncated,
    } for index, transition in enumerate(episode.transitions)]


def _learner(env, seed: int, config: QMIXConfig) -> QMIX:
    torch.manual_seed(seed)
    return QMIX(len(env.observation_fields), len(central_features(env, env.get_global_state())),
                len(ACTIONS), len(ROLES), config)


def _snapshot(module) -> tuple:
    return tuple(parameter.detach().clone() for parameter in module.parameters())


def _delta(module, initial: tuple) -> float:
    return torch.linalg.vector_norm(torch.cat([
        (parameter.detach() - old).flatten() for parameter, old in zip(module.parameters(), initial)
    ])).item()


def fixed_run(case: Scenario, seed: int, episodes: int, interval: int, outage: float) -> dict:
    config = QMIXConfig(epsilon_episodes=max(1, episodes * 3 // 4))
    if episodes < config.batch_size or interval < 1:
        raise ValueError("Use at least four episodes and a positive logging interval")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    weights = RewardWeights(outage=outage)
    env = case.environment(weights, resource_aware=True)
    learner = _learner(env, seed, config)
    start_agent, start_mixer = _snapshot(learner.agent), _snapshot(learner.mixer)
    replay = EpisodeReplay(config.replay_size, seed)
    terminal = case.name == "one_step"
    curves = []

    def probe(episode: int) -> dict:
        record, report = play(env, "qmix", seed, network=learner.agent, record=True,
                              include_trace=True, terminal_at_horizon=terminal)
        return {"episode": episode, "updates": learner.updates, "greedy": report,
                "replay_audit": audit_batch(learner, record)}

    curves.append(probe(0))
    log = []
    for index in range(episodes):
        epsilon = config.epsilon(index)
        record, report = play(env, "qmix", seed + index * 2, network=learner.agent,
                              epsilon=epsilon, record=True, terminal_at_horizon=terminal)
        replay.append(record)
        loss = learner.train_batch(replay.sample(config.batch_size)) if len(replay) >= config.batch_size else None
        log.append({"episode": index + 1, "epsilon": epsilon, "loss": loss, **report})
        if (index + 1) % interval == 0 or index + 1 == episodes:
            curves.append(probe(index + 1))
    return {"episodes": episodes, "seed": seed, "outage": outage, "training": log, "probes": curves,
            "agent_delta_l2": _delta(learner.agent, start_agent), "mixer_delta_l2": _delta(learner.mixer, start_mixer)}


def imitation(case: Scenario, seed: int, updates: int) -> dict:
    """Capacity check on a single local demonstration, separate from RL."""
    env = case.environment(resource_aware=True)
    learner = _learner(env, seed, QMIXConfig())
    expert, report = play(env, "rule", seed, record=True)
    batch = collate((expert,))
    optimizer = torch.optim.Adam(learner.agent.parameters(), lr=.003)
    losses = []
    for _ in range(updates):
        logits = unroll(learner.agent, batch)[:, :-1]
        logits = logits.masked_fill(~batch.masks[:, :-1], -torch.inf)
        loss = cross_entropy(logits.flatten(0, 2), batch.actions.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return {"updates": updates, "initial_loss": losses[0], "final_loss": losses[-1],
            "expert": report, "imitator": play(env, "qmix", seed, network=learner.agent, include_trace=True)[1]}


def representation_probe(case: Scenario) -> dict:
    free = replace(case, variant=replace(case.variant, fast_route_energy=0))
    result = {}
    for schema, settings in (
        ("legacy", None), ("aware_without_messages", None),
        ("aware_delayed", AdvertisementSettings(delay=2, expires=4)),
        ("aware_all_dropped", AdvertisementSettings(delay=2, expires=4, drop_every=1)),
    ):
        pair = [spec.environment(resource_aware=schema != "legacy", advertisements=settings)
                for spec in (case, free)]
        times = []
        for time in range(4):
            equal = {role: (pair[0].get_observations()[role] == pair[1].get_observations()[role]
                            and pair[0].get_available_actions()[role] == pair[1].get_available_actions()[role])
                     for role in ROLES}
            times.append({"time": time, "indistinguishable": equal})
            for env in pair:
                env.step({"R1": 0, "R2": 0})
        result[schema] = times
    outcomes = {}
    for name, spec in (("paid", case), ("free", free)):
        outcomes[name] = {}
        for route_role in ROLES:
            env = spec.environment(resource_aware=True)
            _, _, done, masks = env.step({role: int(role == route_role) for role in ROLES})
            while not done:
                _, _, done, masks = env.step({"R1": 0, "R2": 2 if masks["R2"][2] else 0})
            state = env.get_global_state()
            outcomes[name][route_role] = {
                "mission_loss": state["mission_loss"], "events": state["events"],
                "restored": state["trajectory"][-1]["mission_availability"] == 1,
            }
    return {"histories": result, "witnesses": outcomes}


def run_diagnostics(output: Path, episodes: int, seeds: tuple[int, ...], interval: int,
                    imitation_updates: int, design_path: Path | None = None,
                    held_episodes: int = 96) -> dict:
    if not seeds or len(set(seeds)) != len(seeds) or imitation_updates < 0:
        raise ValueError("Supply unique seeds and nonnegative imitation updates")
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    cases = fixed_cases()
    summary = {"one_step_outcomes": one_step_outcomes(cases["one_step"]),
               "representation": representation_probe(cases["scarce"]), "runs": {}}
    for name, case in cases.items():
        summary["runs"][name] = {}
        for seed in seeds:
            report = fixed_run(case, seed, episodes, interval, 0)
            (output / f"{name}-{seed}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            last = report["probes"][-1]["greedy"]
            summary["runs"][name][str(seed)] = {
                "restored": last["recovery_success"], "mission_loss": last["mission_loss"],
                "restored_at_probes": [probe["episode"] for probe in report["probes"]
                                       if probe["greedy"]["recovery_success"]],
                "updates": report["probes"][-1]["updates"],
                "agent_delta_l2": report["agent_delta_l2"], "mixer_delta_l2": report["mixer_delta_l2"],
            }
        if imitation_updates:
            report = imitation(case, seeds[0], imitation_updates)
            (output / f"{name}-imitation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            summary["runs"][name]["imitation_restored"] = report["imitator"]["recovery_success"]
    if design_path is not None:
        design = json.loads(design_path.read_text(encoding="utf-8"))
        suites = {split: tuple(Scenario.from_record(record) for record in records)
                  for split, records in design["suites"].items()}
        settings = AdvertisementSettings(**design["observation_ablation"])
        weights = RewardWeights(**design["reference_reward"])
        directory = output / "frozen"
        train(directory, held_episodes, seeds[0], QMIXConfig(), scenarios=suites["train"],
              weights=weights, resource_aware=True, advertisements=settings)
        report = evaluate(directory / "model.pt", design["evaluation_seed"], scenarios=suites["held_out"])
        (directory / "held-out.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        recoverable = [case.name for case in suites["held_out"] if case.impossible_reason is None]
        summary["held_out"] = {method: {
            "restored": sum(report["scenarios"][name][method]["recovery_success"] for name in recoverable),
            "cases": len(recoverable),
            "mission_loss": mean(report["scenarios"][name][method]["mission_loss"] for name in recoverable),
        } for method in ("qmix", "rule", "random")}
    summary["runtime_seconds"] = perf_counter() - start
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
