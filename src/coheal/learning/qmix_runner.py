"""CPU train/evaluate entry points on the existing CoHeal scenarios."""

from dataclasses import asdict
from itertools import accumulate
from pathlib import Path
from time import perf_counter
import json

import torch

from coheal.learning.environment import ACTIONS, ROLES, RecoveryEnvironment, RewardWeights
from coheal.learning.policies import RandomValidPolicy, resource_rule, rule_based_action
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.learning.qmix import QMIX, QMIXConfig
from coheal.learning.qmix_networks import AgentNetwork, LocalController
from coheal.learning.replay import Episode, EpisodeReplay, Frame, Transition
from coheal.scenarios.learning_demo import make_learning_environment
from coheal.scenarios.qmix_scenarios import Scenario

SCENARIOS = ("cooperative", "seed_recovery")


def central_features(env: RecoveryEnvironment, central: dict) -> dict[str, float]:
    """Versioned training-only encoding of the current authoritative snapshot."""
    state = central["snapshot"]
    network = state.network
    time = central["time"]
    features = {"time": time / 10}
    for name, uav in sorted(network.nodes.items()):
        features[f"{name}.alive"] = float(uav.operational)
        features[f"{name}.energy"] = state.budgets.get((name, "energy"), -1) / 4
    for name, resource in sorted(network.resources.items()):
        features[f"{name}.up"] = float(resource.operational and network.is_operational(resource.host))
    active = {(link.source, link.target) for link in network.links
              if network.is_operational(link.source) and network.is_operational(link.target)
              and link.delivery_ratio >= network.minimum_delivery_ratio
              and link.latency_ms <= network.maximum_link_latency_ms}
    for field in env.observation_fields:
        if field.startswith("link:"):
            pair = tuple(field.removeprefix("link:").split("->"))
            features[field] = float(pair in active)
            features[f"physical:{field}"] = float(any((link.source, link.target) == pair
                                                       for link in state.physical_links))
    for task, service in sorted(state.services.items()):
        features[f"{task}.up"] = float(state.service_up(task))
        for node in sorted(network.nodes):
            features[f"{task}.provider.{node}"] = float(service.provider == node)
        for role in ROLES:
            features[f"{task}.assigned.{role}"] = float(role in service.task.responsible_role_ids)
    for role in ROLES:
        instance = state.instances[role]
        features[f"{role}.enabled"] = float(instance.role.enabled)
        features[f"{role}.authorized"] = float(state.command_owners.get(role) == instance.instance_id)
        for node in sorted(network.nodes):
            features[f"{role}.host.{node}"] = float(instance.role.host == node)
            features[f"{role}.permit.{node}"] = float(state.bootstrap_permits.permits(role, node))
        work = next((item for item in central["pending"] if ("role", role) in item.locks), None)
        features[f"{role}.pending_time"] = (work.due - time) / 10 if work is not None else 0
        for kind in ("ActivateRoute", "AssignRelay", "ReassignTask", "Reconstruct"):
            features[f"{role}.pending.{kind}"] = float(work is not None and type(work.action).__name__ == kind)
    return features


def play(
    env: RecoveryEnvironment, method: str, seed: int, *,
    network: AgentNetwork | None = None, epsilon: float = 0, record: bool = False,
    include_trace: bool = False, terminal_at_horizon: bool = False,
    central=None,
) -> tuple[Episode | None, dict]:
    """``method="central"`` runs one centralized controller: ``central(observations,
    masks, env)`` returns the joint action (used by the GDRR-inspired baseline)."""
    if method == "central" and (central is None or record):
        raise ValueError("A central controller is required and does not use QMIX replay")
    observations = env.reset()
    masks = env.get_available_actions()
    controllers = {}
    if method == "central":
        reset = getattr(central, "reset", None)
        if reset is not None:
            reset()
    elif method == "qmix":
        if network is None:
            raise ValueError("QMIX requires agent weights")
        controllers = {role: LocalController(network, index, seed + index) for index, role in enumerate(ROLES)}
    elif method == "random":
        controllers = {role: RandomValidPolicy(seed + index) for index, role in enumerate(ROLES)}
    elif method != "rule":
        raise ValueError("Unknown policy")
    previous_instances = {}
    time = 0.0
    frames = []
    transitions = []
    decisions = []
    episode_return = 0.0
    done = False
    while True:
        instances = {role: env.get_local_instance_id(role) for role in ROLES}
        resets = tuple(instances[role] != previous_instances.get(role) for role in ROLES)
        if record:
            central = env.get_global_state(include_history=False)
            frames.append(Frame(tuple(observations[role] for role in ROLES),
                                tuple(central_features(env, central).values()),
                                tuple(masks[role] for role in ROLES), resets))
        if done:
            break
        if method == "qmix":
            for role, reset in zip(ROLES, resets):
                if reset:
                    controllers[role].restore_instance(instances[role])
            joint = {role: controllers[role].select(observations[role], masks[role], epsilon) for role in ROLES}
        elif method == "central":
            joint = central(observations, masks, env)
        else:
            joint = {role: (
                resource_rule(observations[role], masks[role], env.observation_fields)
                if method == "rule" and env.resource_aware else
                (rule_based_action if method == "rule" else controllers[role])(observations[role], masks[role])
            ) for role in ROLES}
        previous_instances = instances
        if include_trace:
            decisions.append({
                "local_observations": observations, "masks": masks, "actions": joint,
                "q_values": {role: controllers[role].last_values for role in ROLES}
                if method == "qmix" else None,
            })
        observations, reward, done, masks = env.step(joint)
        episode_return += reward
        if record:
            new_time = env.get_global_state(include_history=False)["time"]
            transitions.append(Transition(tuple(joint[role] for role in ROLES), reward,
                                          new_time - time, terminal=done and terminal_at_horizon,
                                          truncated=done and not terminal_at_horizon))
            time = new_time
    central = env.get_global_state()
    rows = central["trajectory"]
    events = central["events"]
    fault_time = next((event["time"] for event in events if event["kind"] == "failure"
                       and event["mission_availability"] < 1), None)
    recovery_time = next((event["time"] - fault_time for event in events
                          if fault_time is not None and event["time"] >= fault_time
                          and event.get("restored") and event["mission_availability"] == 1), None)
    counts = {role: {action: sum(row["actions"][role] == index for row in rows)
                     for index, action in enumerate(ACTIONS)} for role in ROLES}
    metrics = {
        "return": episode_return, "mission_loss": central["mission_loss"],
        "recovery_success": rows[-1]["mission_availability"] == 1,
        "recovery_time_seconds": recovery_time,
        "horizon_capped_recovery_seconds": (
            recovery_time if recovery_time is not None else rows[-1]["time"] - fault_time
            if fault_time is not None else None
        ),
        "action_counts": counts,
        "invalid_actions": sum(event.get("reason") == "masked" for event in events),
        "rejections": sum(event["kind"] == "rejected" for event in events),
        "invalidated_actions": sum(event.get("phase") == "completion" and event["kind"] == "rejected"
                                   for event in events),
        "energy": sum(event.get("energy", 0) for event in events),
        "communication_bytes": sum(event.get("bytes", 0) for event in events),
        "advertisement_bytes": sum(event["bytes"] for event in events
                                   if event["kind"] == "advertisement_sent"),
        "conflicts": sum(event.get("reason") == "conflict" for event in events),
        "noop_fraction": sum(counts[role]["NOOP"] for role in ROLES) / (len(ROLES) * len(rows)),
        "legal_relay_noops": sum(row["actions"][role] == 0 and row["masks"][role][2]
                                 for row in rows for role in ROLES),
    }
    if include_trace:
        metrics["events"] = events
        metrics["availability"] = [[row["time"], row["mission_availability"]] for row in rows]
        outage_penalties = accumulate(row["reward_components"].get("outage", 0.0) for row in rows)
        # Recover the weighted contribution from the actual configured reward.
        outage_penalties = (penalty * env.reward_weights.outage for penalty in outage_penalties)
        metrics["decisions"] = [
            {**decision, "time": row["time"] - 1, "reward_components": row["reward_components"],
             "step_reward": row["reward"], "outage_seconds": row["outage_seconds"],
             "elapsed_seconds": 1, "cumulative_outage_seconds": row["mission_loss"],
             "cumulative_outage_penalty": penalty,
             "next_availability": row["mission_availability"], "events": row["events"]}
            for decision, row, penalty in zip(decisions, rows, outage_penalties)
        ]
    return (Episode(tuple(frames), tuple(transitions)) if record else None), metrics


def _environment(scenario: str) -> RecoveryEnvironment:
    return make_learning_environment(reconstruct=scenario == "seed_recovery")


def train(output: Path, episodes: int, seed: int, config: QMIXConfig, *,
          scenarios: tuple[Scenario, ...] = (), validation: tuple[Scenario, ...] = (),
          weights: RewardWeights = RewardWeights(), updates_per_episode: int = 1,
          validation_interval: int = 16, resource_aware: bool = False,
          advertisements: AdvertisementSettings | None = None) -> dict:
    if episodes < config.batch_size:
        raise ValueError("Training requires at least one replay batch of episodes")
    if updates_per_episode < 1 or validation_interval < 1:
        raise ValueError("Update and validation intervals must be positive")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    output.mkdir(parents=True, exist_ok=True)
    output_files = [output / name for name in ("model.pt", "config.json", "training.jsonl")]
    if any(file.exists() for file in output_files):
        raise FileExistsError("Choose a fresh QMIX output directory")
    options = {"resource_aware": resource_aware, "advertisements": advertisements}
    env = make_learning_environment(**options)
    state_fields = tuple(central_features(env, env.get_global_state()))
    dimensions = (len(env.observation_fields), len(state_fields), len(ACTIONS), len(ROLES))
    learner = QMIX(*dimensions, config)
    replay = EpisodeReplay(config.replay_size, seed)
    start = perf_counter()
    validation_curve = []
    with output_files[2].open("x", encoding="utf-8") as log:
        for index in range(episodes):
            spec = scenarios[index % len(scenarios)] if scenarios else None
            scenario = spec.name if spec is not None else SCENARIOS[index % len(SCENARIOS)]
            episode_env = spec.environment(weights, **options) if spec is not None else make_learning_environment(
                reconstruct=scenario == "seed_recovery", weights=weights, **options,
            )
            if episode_env.observation_fields != env.observation_fields:
                raise ValueError("Training scenario changes the observation schema")
            epsilon = config.epsilon(index)
            episode, metrics = play(episode_env, "qmix", seed + index * 2,
                                    network=learner.agent, epsilon=epsilon, record=True)
            replay.append(episode)
            losses = [learner.train_batch(replay.sample(config.batch_size))
                      for _ in range(updates_per_episode)] if len(replay) >= config.batch_size else []
            loss = sum(losses) / len(losses) if losses else None
            row = {"episode": index + 1, "scenario": scenario, "epsilon": epsilon, "loss": loss, **metrics}
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if validation and ((index + 1) % validation_interval == 0 or index + 1 == episodes):
                validation_curve.append({
                    "episode": index + 1,
                    "cases": {case.name: play(case.environment(weights, **options), "qmix", seed,
                                             network=learner.agent)[1] for case in validation},
                })
    metadata = {
        "format": 1, "label": "SYNTHETIC VALIDATION DATA", "seed": seed,
        "episodes": episodes, "dimensions": dimensions, "config": asdict(config),
        "observation_fields": env.observation_fields, "state_fields": state_fields,
        "roles": ROLES, "actions": ACTIONS, "torch_version": str(torch.__version__),
        "reward_weights": asdict(weights), "updates_per_episode": updates_per_episode,
        "training_scenarios": [case.name for case in scenarios],
        "resource_aware": resource_aware, "advertisements": asdict(advertisements) if advertisements else None,
    }
    torch.save({"format": 1, "agent": learner.agent.state_dict(), "mixer": learner.mixer.state_dict()}, output_files[0])
    output_files[1].write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    if validation:
        (output / "validation.json").write_text(json.dumps(validation_curve, indent=2), encoding="utf-8")
    return {"checkpoint": str(output_files[0]), "updates": learner.updates, "last": row,
            "validation_curve": validation_curve,
            "runtime_seconds": perf_counter() - start}


def evaluate(checkpoint: Path, seed: int, *, scenarios: tuple[Scenario, ...] = (),
             weights: RewardWeights | None = None, resource_aware: bool | None = None) -> dict:
    torch.set_num_threads(1)
    metadata = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    saved_schema = metadata.get("resource_aware", False)
    if resource_aware is not None and resource_aware != saved_schema:
        raise ValueError("Checkpoint observation schema does not match the requested representation")
    options = {"resource_aware": saved_schema, "advertisements": (
        AdvertisementSettings(**metadata["advertisements"]) if metadata.get("advertisements") else None
    )}
    env = make_learning_environment(**options)
    if (metadata["format"] != 1 or tuple(metadata["observation_fields"]) != env.observation_fields
            or tuple(metadata["roles"]) != ROLES or tuple(metadata["actions"]) != ACTIONS):
        raise ValueError("Checkpoint schema does not match the environment")
    observations, _, actions, roles = metadata["dimensions"]
    config = QMIXConfig(**metadata["config"])
    network = AgentNetwork(observations, actions, roles, config.agent_hidden, config.previous_action)
    checkpoint_state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if checkpoint_state["format"] != 1:
        raise ValueError("Unsupported checkpoint format")
    network.load_state_dict(checkpoint_state["agent"])
    network.eval()
    weights = weights or RewardWeights(**metadata.get("reward_weights", {}))
    return {
        "label": "SYNTHETIC VALIDATION DATA", "seed": seed,
        "scenarios": {name: {
            method: play(make_env(), method, seed, network=network, include_trace=True)[1]
            for method in ("qmix", "rule", "random")
        } for name, make_env in (
            [(case.name, lambda case=case: case.environment(weights, **options)) for case in scenarios]
            if scenarios else [(name, lambda name=name: make_learning_environment(
                reconstruct=name == "seed_recovery", weights=weights, **options,
            )) for name in SCENARIOS]
        )},
    }
