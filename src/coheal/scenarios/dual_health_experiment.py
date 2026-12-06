"""Paired Phase 10A dual-health validation using the frozen two-role QMIX policy.

Only the environment adapter reads simulator events, after a step.  The four
deployable decision paths receive role-local observations, masks, controller
memory, and prior sanitized acknowledgements.  The oracle arm is explicitly
an offline upper-bound comparator.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

import torch

from coheal.learning.environment import ACTIONS, ROLES
from coheal.learning.conservative_health import ConservativeHealthMonitor, weights_match
from coheal.learning.health import (
    AIHealth, DecisionEvidence, DifficultyReference, EvidenceState, FrozenHealthReference,
    HealthAssessment, HealthAwareController, MonitorConfig, PolicyHealthMonitor, ResponseMode,
    decision_score,
)
from coheal.learning.policies import rule_based_action
from coheal.learning.policy_artifact import RecoveryPolicyArtifact
from coheal.learning.qmix_networks import LocalController
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.simulation.messages import MessageSettings
from coheal.simulation.messages import Message, MessageBus
from coheal.scenarios.learning_demo import LearningVariant, make_learning_environment


@dataclass(frozen=True)
class Intervention:
    name: str
    variant: LearningVariant
    damage_roles: tuple[str, ...] = ()
    observation_corruption: tuple[str, ...] = ()
    benign_shift: tuple[str, ...] = ()
    stale: bool = False
    difficult: bool = False
    damage_style: str = "noop_bias"
    observation_style: str = "links"
    authorized: bool = True

    def __post_init__(self) -> None:
        if (self.damage_style not in ("noop_bias", "route_bias")
                or self.observation_style not in ("links", "task_up") or not set(
                self.damage_roles + self.observation_corruption + self.benign_shift) <= set(ROLES)):
            raise ValueError("Unknown role or parameter intervention")

    @property
    def difficulty(self) -> str:
        return "hard" if self.difficult else "ordinary"


@dataclass(frozen=True)
class Arm:
    name: str
    operational_response: bool = False
    ai_monitor: bool = False
    reassignment: bool = False
    dependency_selection: bool = False
    conservative_fallback: bool = False
    verified_alternative: bool = False
    oracle: bool = False
    rule_monitor: bool = False
    diagnosis: str = "phase09b"
    response: str = "legacy"
    random_alarm_rate: float = 0.


ARMS = (
    Arm("A_STANDARD_QMIX"),
    Arm("B_OPERATIONAL", operational_response=True, dependency_selection=True),
    Arm("C_AI_HEALTH", ai_monitor=True, reassignment=True,
        conservative_fallback=True, verified_alternative=True),
    Arm("D_DUAL", operational_response=True, ai_monitor=True, reassignment=True,
        dependency_selection=True, conservative_fallback=True, verified_alternative=True),
    Arm("E_ORACLE", operational_response=True, reassignment=True,
        dependency_selection=True, conservative_fallback=True, verified_alternative=True, oracle=True),
    Arm("ABL_NO_OPERATIONAL", ai_monitor=True, reassignment=True,
        conservative_fallback=True, verified_alternative=True),
    Arm("ABL_NO_AI", operational_response=True, dependency_selection=True),
    Arm("ABL_NO_REASSIGNMENT", operational_response=True, ai_monitor=True,
        dependency_selection=True, conservative_fallback=True, verified_alternative=True),
    Arm("ABL_NO_DEPENDENCY_SELECTION", operational_response=True, ai_monitor=True,
        reassignment=True, conservative_fallback=True, verified_alternative=True),
    Arm("ABL_NO_FALLBACK", operational_response=True, ai_monitor=True,
        reassignment=True, dependency_selection=True),
    Arm("C_AI_NO_REASSIGNMENT", ai_monitor=True,
        conservative_fallback=True, verified_alternative=True),
    Arm("RULE_MONITOR", operational_response=True, ai_monitor=True, reassignment=True,
        dependency_selection=True, conservative_fallback=True, rule_monitor=True),
)


def conditions(split: str, seed: int) -> tuple[Intervention, ...]:
    """Predeclared paired cases; held-out timing/energy differ from calibration."""
    if split not in ("calibration", "validation", "held_out"):
        raise ValueError("Unknown split")
    timing = (seed % 5) * .25 + {"calibration": 0, "validation": .25,
                                "held_out": .5}[split]
    energy = 2 + ((seed // 7 + (split == "held_out")) % 2)
    healthy = LearningVariant(route_active=True, assignments=("R1", "R2"),
                              relay_energy=energy, failure_time=timing, horizon=12)
    isolated = replace(healthy, route_active=False)
    difficult = replace(healthy, route_active=False, priced_routes=True,
                        relay_energy=1, fast_route_energy=1)
    stale = replace(healthy, remove_telemetry=True)
    return (
        Intervention("both_healthy", healthy),
        Intervention("r1_isolated", isolated),
        Intervention("r1_policy_damage", replace(healthy, assignments=("R1",)), damage_roles=("R1",)),
        Intervention("r1_isolated_r2_damage", isolated, damage_roles=("R2",)),
        Intervention("both_policy_damage", healthy, damage_roles=ROLES),
        Intervention("stale_telemetry", stale, stale=True),
        Intervention("difficult_healthy", difficult, difficult=True),
        Intervention("benign_distribution_shift", healthy, benign_shift=("R1",)),
        Intervention("observation_corruption", replace(healthy, assignments=("R1",)),
                     observation_corruption=("R1",)),
        Intervention("parameter_perturbation", replace(healthy, assignments=("R1",)),
                     damage_roles=("R1",), damage_style="route_bias"),
    )


def _selected(experiment: Path, training_seed: int = 7) -> tuple[RecoveryPolicyArtifact, dict]:
    run = experiment / "MATRA_INSPIRED_CAPACITY" / f"seed-{training_seed}"
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    row = next(item for item in history["history"] if item["episode"] == history["selected_episode"])
    checkpoint = run / row["checkpoint"]
    config = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    artifact = RecoveryPolicyArtifact.from_checkpoint(checkpoint,
        f"capacity-seed{training_seed}-episode{row['episode']}")
    artifact.load(artifact.metadata)  # Strict schema/hash/weight verification.
    return artifact, config


def _observation(row: tuple[float, ...], case: Intervention, role: str,
                 fields: tuple[str, ...]) -> tuple[float, ...]:
    if role not in case.observation_corruption + case.benign_shift:
        return row
    values = list(row)
    if role in case.observation_corruption:
        for index, name in enumerate(fields):
            if (case.observation_style == "task_up" and name.startswith("task:")
                    and name.endswith(":up") and values[index] == 0):
                values[index] = 1.0
            elif (case.observation_style == "links" and name.startswith("link:")
                  and values[index] >= 0):
                values[index] = 1.0 - values[index]
    else:
        for index, name in enumerate(fields):
            if name.startswith("node:") and name.endswith(":energy") and values[index] >= 0:
                values[index] = min(1.0, values[index] + .25)
    return tuple(values)


def _evidence(role: str, time: float, before: tuple[float, ...], after: tuple[float, ...],
              mask: tuple[bool, ...], selected: int, events: list[dict],
              fields: tuple[str, ...], case: Intervention) -> DecisionEvidence:
    task_index = next(index for index, name in enumerate(fields) if name.startswith("task:") and name.endswith(":up"))
    age_index = fields.index("node:D1:report_age")
    known = before[task_index] >= 0 and after[task_index] >= 0
    valid = known
    age = max(0., before[age_index]) * case.variant.horizon if before[age_index] >= 0 else 99.
    relevant = [event for event in events if event.get("action", "").startswith(role + "_")
                and event["kind"] in ("completed", "rejected")]
    completion = next((event for event in relevant if event["kind"] == "completed"), None)
    rejection = next((event for event in relevant if event["kind"] == "rejected"), None)
    missed = selected == 0 and before[task_index] == 0 and any(mask[1:])
    confirmed = valid and (completion is not None or rejection is not None or missed)
    restored = bool(completion) and after[task_index] == 1 and before[task_index] == 0
    progress = (.25 if completion and not restored and
                ("route" in completion["action"] or "handoff" in completion["action"]) else 0.)
    return DecisionEvidence(time, before, valid, age,
        EvidenceState.CONFIRMED if confirmed else EvidenceState.UNKNOWN,
        task_completed=restored, recovery_progress=progress,
        unnecessary_action=missed, rejected=rejection is not None,
        energy=completion.get("energy", 0) if completion else 0,
        communication_bytes=completion.get("bytes", 0) if completion else 0,
        difficulty=case.difficulty)


def _reference(artifact: RecoveryPolicyArtifact, config: dict, seed: int,
               transport: MessageSettings | None = None) -> FrozenHealthReference:
    rows: dict[str, list[DecisionEvidence]] = {"ordinary": [], "hard": []}
    for case in conditions("calibration", seed):
        clean_case = replace(case, damage_roles=(), observation_corruption=(), benign_shift=())
        result = _episode(clean_case, Arm("CALIBRATION"), artifact, config, seed,
                          reference=None, split="calibration", keep_trace=False,
                          collect_evidence=True, transport=transport)
        for item in result["evidence"]:
            if item.outcome is EvidenceState.CONFIRMED and item.observation_valid:
                rows[item.difficulty].append(item)
    references = {}
    for difficulty, items in rows.items():
        if not items:
            continue
        width = len(items[0].observation)
        means = tuple(mean(item.observation[index] for item in items) for index in range(width))
        stds = tuple(max(1e-3, (stdev([item.observation[index] for item in items])
                                  if len(items) > 1 else 0.)) for index in range(width))
        scores = [decision_score(item, MonitorConfig()) for item in items]
        references[difficulty] = DifficultyReference(mean(scores),
            stdev(scores) if len(scores) > 1 else 0., means, stds, len(items))
    if not references:
        raise ValueError("No verified validation evidence for monitor calibration")
    return FrozenHealthReference(artifact.metadata.version, artifact.digest, "validation", references)


def _assessment(reference: FrozenHealthReference, time: float, state: AIHealth) -> HealthAssessment:
    return HealthAssessment(time, state, 1.0, 1.0, 0, 0, None, None, None, False,
                            ("oracle_label" if state is AIHealth.DEGRADED else "no_monitor_evidence",),
                            reference.policy_version, reference.artifact_digest)


def evaluated_response(observation: tuple[float, ...], mask: tuple[bool, ...],
                       fields: tuple[str, ...], proposed: int, clean: int,
                       peer_health: str | None, peer_operational: float | None) -> tuple[int, str]:
    """Select a legal immediate response from local prices and delivered peer health."""
    task_index = next(index for index, name in enumerate(fields)
                      if name.startswith("task:") and name.endswith(":up"))
    if observation[0] != 1 or observation[task_index] != 0:
        return 0, "abstain_unknown_or_unavailable"
    options = []
    for action, source in ((proposed, "continue_learned"), (clean, "verified_alternative"),
                           (rule_based_action(observation, mask), "deterministic_fallback")):
        if action not in (1, 2) or not mask[action]:
            continue
        energy_name = f"quote:{action}:energy"
        duration_name = f"quote:{action}:seconds"
        energy = observation[fields.index(energy_name)] if energy_name in fields else 0.
        duration = observation[fields.index(duration_name)] if duration_name in fields else 0.
        if energy < 0 or duration < 0:
            continue
        score = (10. if action == 2 else 5.) - .1 * energy - .1 * duration
        options.append((score, action, source))
    if (mask[3] and peer_health == AIHealth.HEALTHY.value
            and peer_operational == 1):
        options.append((4., 3, "authorized_delegation"))
    if not options:
        return 0, "abstain_no_verified_option"
    _, action, source = max(options, key=lambda item: (item[0], item[2] == "verified_alternative"))
    return action, source


class _RuleMonitor:
    """Two consecutive verified poor decisions; a deliberately simple comparator."""

    def __init__(self, reference: FrozenHealthReference) -> None:
        self.reference = reference
        self.reset()

    def reset(self, instance_id: str | None = None) -> None:
        self.assessment = None
        self.bad = self.good = 0

    def observe(self, item: DecisionEvidence) -> HealthAssessment:
        if (item.outcome is EvidenceState.CONFIRMED and item.observation_valid
                and item.observation_age <= 2):
            if item.rejected or item.unnecessary_action:
                self.bad += 1
                self.good = 0
            else:
                self.good += 1
                self.bad = 0
            state = (AIHealth.DEGRADED if self.bad >= 2 else
                     AIHealth.HEALTHY if self.good >= 2 else AIHealth.UNKNOWN)
        else:
            self.bad = self.good = 0
            state = AIHealth.UNKNOWN
        self.assessment = _assessment(self.reference, item.timestamp, state)
        return self.assessment


def _episode(case: Intervention, arm: Arm, artifact: RecoveryPolicyArtifact, config: dict,
             seed: int, *, reference: FrozenHealthReference | None,
             split: str = "held_out",
             keep_trace: bool = False, collect_evidence: bool = False,
             transport: MessageSettings | None = None) -> dict:
    ads = AdvertisementSettings(**config["advertisements"])
    env = make_learning_environment(variant=case.variant, resource_aware=True,
                                    advertisements=ads, telemetry=transport,
                                    authorized=case.authorized)
    if tuple(env.observation_fields) != artifact.metadata.observations:
        raise ValueError("Checkpoint and episode observation schemas differ")
    live, alternatives, monitors = {}, {}, {}
    monitor_config = MonitorConfig(window_size=6, minimum_samples=2,
        maximum_observation_age=2, minimum_coverage=.5, degradation_margin=.25,
        degraded_hysteresis=2, healthy_hysteresis=2)
    for index, role in enumerate(ROLES):
        model = artifact.load(artifact.metadata)
        if role in case.damage_roles:
            with torch.no_grad():
                model.output.weight.zero_()
                model.output.bias.zero_()
                model.output.bias[0 if case.damage_style == "noop_bias" else 1] = 100.
        live[role] = LocalController(model, index, seed)
        live[role].restore_instance(env.get_local_instance_id(role))
        alternatives[role] = LocalController(artifact.load(artifact.metadata), index, seed)
        alternatives[role].restore_instance(env.get_local_instance_id(role))
        if reference is not None and arm.ai_monitor:
            monitors[role] = (ConservativeHealthMonitor(reference, monitor_config)
                              if arm.diagnosis == "conservative" else
                              _RuleMonitor(reference) if arm.rule_monitor
                              else PolicyHealthMonitor(reference, monitor_config))
            monitors[role].reset(env.get_local_instance_id(role))
    trace, evidence_rows, decisions = [], [], []
    detections = ({role: 0. for role in case.damage_roles + case.observation_corruption}
                  if arm.oracle else {})
    count_sources: dict[str, int] = {}
    monitor_seconds = 0.
    fallback_on_healthy = fallback_decisions = 0
    pending_context: dict[str, tuple[tuple[float, ...], tuple[bool, ...], int, str]] = {}
    health_bus = MessageBus(transport) if transport is not None else None
    health_sequence = 0
    random_source = Random(seed + int.from_bytes(sha256(case.name.encode()).digest()[:4], "big"))
    started = perf_counter()
    done = False
    fields = tuple(env.observation_fields)
    task_index = next(index for index, name in enumerate(fields) if name.startswith("task:") and name.endswith(":up"))
    while not done:
        current = env.get_observations()
        masks = env.get_available_actions()
        before = {role: _observation(current[role], case, role, fields) for role in ROLES}
        selected, sources, health, q_values = {}, {}, {}, {}
        time = len(trace)
        transport_state = env.get_global_state(include_history=False)["snapshot"] if health_bus else None
        if health_bus is not None:
            health_bus.advance(time, reachable=transport_state.network.reachable)
        for role in ROLES:
            instance = env.get_local_instance_id(role)
            if live[role].instance != instance:
                live[role].restore_instance(instance)
                alternatives[role].restore_instance(instance)
                if role in monitors:
                    monitors[role].reset(instance)
            proposed = live[role].select(before[role], masks[role])
            q_values[role] = live[role].last_values
            if arm.oracle:
                status = AIHealth.DEGRADED if role in case.damage_roles + case.observation_corruption else AIHealth.HEALTHY
                assessment = _assessment(reference, time, status)
            elif arm.response == "random":
                status = (AIHealth.DEGRADED if random_source.random() < arm.random_alarm_rate
                          else AIHealth.UNKNOWN)
                assessment = _assessment(reference, time, status)
                if status is AIHealth.DEGRADED and role not in detections:
                    detections[role] = time
            elif arm.ai_monitor:
                assessment = monitors[role].assessment or _assessment(reference, time, AIHealth.UNKNOWN)
            else:
                assessment = None
            health[role] = assessment.state.value if assessment else "UNMONITORED"
            degraded = assessment is not None and assessment.state is AIHealth.DEGRADED
            other = ROLES[1 - ROLES.index(role)]
            if arm.oracle:
                peer_state = (AIHealth.DEGRADED.value if other in
                              case.damage_roles + case.observation_corruption else AIHealth.HEALTHY.value)
                peer_operational = before[other][0]
            elif health_bus is not None:
                packet = health_bus.observe(transport_state.instances[role].role.host,
                    transport_state.instances[other].role.host, "health:" + other, time)
                peer_state = packet["state"] if packet else None
                peer_operational = packet["operational"] if packet else None
            else:
                peer_state = (monitors[other].assessment.state.value if other in monitors
                              and monitors[other].assessment is not None else None)
                peer_operational = before[other][0]
            peer_degraded = peer_state == AIHealth.DEGRADED.value
            if arm.response == "always_rule":
                choice, source = rule_based_action(before[role], masks[role]), "always_fallback"
            elif arm.response == "evaluated" and degraded:
                clean = alternatives[role].select(before[role], masks[role])
                choice, source = evaluated_response(before[role], masks[role], fields,
                    proposed, clean, peer_state, peer_operational)
            elif arm.response != "never" and degraded and arm.reassignment and masks[role][3] and not peer_degraded:
                choice, source = 3, "reassignment"
            elif arm.response != "never" and degraded:
                fallback = ((lambda obs, mask, r=role: alternatives[r].select(obs, mask))
                            if arm.verified_alternative else rule_based_action)
                mode = (ResponseMode.CONSERVATIVE_FALLBACK if arm.conservative_fallback or
                        arm.verified_alternative else ResponseMode.ABSTAIN)
                response = HealthAwareController(lambda _obs, _mask: proposed, fallback, mode).select(
                    before[role], masks[role], assessment)
                choice = response.action
                source = ("verified_alternative" if arm.verified_alternative and response.source == "fallback"
                          else response.source)
            elif (arm.operational_response and arm.dependency_selection and
                  before[role][0] == 1 and before[role][task_index] == 0 and masks[role][2]):
                choice, source = 2, "operational_selection"
            else:
                choice, source = proposed, "learned"
            if not masks[role][choice]:
                choice, source = 0, "abstain"
            selected[role], sources[role] = choice, source
            count_sources[source] = count_sources.get(source, 0) + 1
            if source in ("verified_alternative", "fallback", "abstain",
                          "deterministic_fallback", "always_fallback"):
                fallback_decisions += 1
                if role not in case.damage_roles + case.observation_corruption:
                    fallback_on_healthy += 1
            if choice:
                pending_context[f"{role}_{('route', 'relay', 'handoff')[choice - 1]}"] = (
                    before[role], masks[role], choice, source)
        after, _, done, _ = env.step(selected)
        decisions.append((selected["R1"], selected["R2"]))
        diagnostic = env.get_global_state()["trajectory"][-1]
        central_acknowledgements = ([{key: event[key] for key in
                                    ("time", "kind", "action", "energy", "bytes") if key in event}
                                    for event in diagnostic["events"]] if transport is None else [])
        evidences = {}
        for role in ROLES:
            acknowledgements = (central_acknowledgements if transport is None else [
                {**ack, "time": ack["received"]} for ack in env.get_local_acknowledgements(role)])
            outcome = next((event for event in acknowledgements
                            if event["kind"] in ("completed", "rejected")
                            and event["action"].startswith(role + "_")), None)
            original = pending_context.pop(outcome["action"], None) if outcome else None
            context = original or (before[role], masks[role], selected[role], sources[role])
            item = _evidence(role, outcome["time"] if outcome else diagnostic["time"],
                             context[0], _observation(after[role], case, role, fields),
                             context[1], context[2], [outcome] if outcome else [], fields, case)
            evidence_rows.append(item)
            evidences[role] = item.outcome.value
            if role in monitors and (context[3] == "learned" or
                                     arm.diagnosis == "conservative"):
                tick = perf_counter()
                if arm.diagnosis == "conservative":
                    observed = (item if context[3] == "learned" else replace(
                        item, outcome=EvidenceState.UNKNOWN, task_completed=False,
                        unnecessary_action=False, rejected=False, recovery_progress=0.))
                    assessment = monitors[role].observe(observed,
                        integrity=weights_match(live[role].network, alternatives[role].network))
                else:
                    assessment = monitors[role].observe(item)
                monitor_seconds += perf_counter() - tick
                if assessment.state is AIHealth.DEGRADED and role not in detections:
                    detections[role] = diagnostic["time"]
        if health_bus is not None:
            state = env.get_global_state(include_history=False)["snapshot"]
            for role in ROLES:
                if after[role][0] != 1:
                    continue
                other = ROLES[1 - ROLES.index(role)]
                source_host = state.instances[role].role.host
                target_host = state.instances[other].role.host
                health_sequence += 1
                assessment = monitors[role].assessment if role in monitors else None
                health_bus.send(Message(source_host, target_host, "health:" + role,
                    {"state": assessment.state.value if assessment else AIHealth.UNKNOWN.value,
                     "operational": after[role][0]}, diagnostic["time"], health_sequence, 16),
                    link_available=state.network.reachable(source_host, target_host))
        if keep_trace:
            trace.append({"time": diagnostic["time"], "actions": dict(selected),
                          "q_values": q_values,
                          "sources": sources, "health_before": health,
                          "evidence": evidences, "observations": before, "masks": masks,
                          "events": diagnostic["events"], "mission_availability": diagnostic["mission_availability"],
                          "mission_loss": diagnostic["mission_loss"]})
        else:
            trace.append(None)
    final = env.get_global_state()
    trajectory = final["trajectory"]
    events = final["events"]
    restoration = next((event["time"] - case.variant.failure_time for event in events
                        if event["time"] >= case.variant.failure_time
                        and event.get("mission_availability") == 1), None)
    if restoration is None:
        restoration = next((row["time"] - case.variant.failure_time for row in trajectory
                            if row["mission_availability"] == 1 and row["time"] >= case.variant.failure_time), None)
    completed = sum(event["kind"] == "completed" for event in events)
    rejected = sum(event["kind"] == "rejected" for event in events)
    energy = sum(event.get("energy", 0) for event in events)
    bytes_sent = sum(event.get("bytes", 0) for event in events)
    completed_tasks = len({name for event in events for name in event.get("restored", ())})
    wasted_lower_bound = sum(event.get("energy", 0)
        for index, row in enumerate(trajectory) if index and trajectory[index - 1]["mission_availability"] == 1
        for event in row["events"] if event["kind"] == "completed")
    result = {"case": case.name, "arm": arm.name, "seed": seed, "split": split,
              "fault_labels_offline": {"model_damage": list(case.damage_roles),
                                      "damage_style": case.damage_style if case.damage_roles else None,
                                      "observation_corruption": list(case.observation_corruption),
                                      "observation_style": case.observation_style,
                                      "benign_shift": list(case.benign_shift)},
              "restored": restoration is not None,
              "failure_time": case.variant.failure_time,
              "decisions": decisions,
              "restoration_delay": restoration,
              "mission_loss": final["mission_loss"],
              "completed_commands": completed, "completed_tasks": completed_tasks,
              "unresolved_services": [name for name, up in
                  trajectory[-1]["mission_services"].items() if not up],
              "rejected_commands": rejected, "energy": energy, "communication_bytes": bytes_sent,
              "confirmed_wasted_energy_lower_bound": wasted_lower_bound,
              "detections": detections, "decision_sources": count_sources,
              "fallback_on_healthy_decisions": fallback_on_healthy,
              "fallback_decisions": fallback_decisions,
              "monitor_seconds": monitor_seconds, "episode_wall_seconds": perf_counter() - started,
              "telemetry_bytes": final["telemetry_sent_bytes"],
              "ack_bytes": final["ack_sent_bytes"],
              "health_report_bytes": health_bus.sent_bytes if health_bus else 0,
              "trace": trace if keep_trace else None}
    if collect_evidence:
        result["evidence"] = evidence_rows
    return result


def _summaries(rows: list[dict]) -> dict:
    result = {}
    for arm in ARMS:
        subset = [row for row in rows if row["arm"] == arm.name]
        if not subset:
            continue
        per_seed = []
        for seed in sorted({row["seed"] for row in subset}):
            selected = [row for row in subset if row["seed"] == seed]
            per_seed.append({"seed": seed, "mission_loss_mean": mean(row["mission_loss"] for row in selected),
                             "successes": sum(row["restored"] for row in selected),
                             "rejections": sum(row["rejected_commands"] for row in selected),
                             "energy": sum(row["energy"] for row in selected)})
        result[arm.name] = {"episodes": len(subset),
            "restorations": sum(row["restored"] for row in subset),
            "mission_loss_mean": mean(row["mission_loss"] for row in subset),
            "restoration_delay_mean_successes_only": (mean(row["restoration_delay"] for row in subset
                if row["restoration_delay"] is not None) if any(row["restored"] for row in subset) else None),
            "rejections": sum(row["rejected_commands"] for row in subset),
            "energy": sum(row["energy"] for row in subset),
            "communication_bytes": sum(row["communication_bytes"] for row in subset),
            "unnecessary_fallback_decisions": sum(row["fallback_on_healthy_decisions"] for row in subset),
            "fallback_decisions": sum(row["fallback_decisions"] for row in subset),
            "unnecessary_fallback_rate": (sum(row["fallback_on_healthy_decisions"] for row in subset)
                                           / sum(row["fallback_decisions"] for row in subset)
                                           if sum(row["fallback_decisions"] for row in subset) else None),
            "completed_tasks": sum(row["completed_tasks"] for row in subset),
            "wasted_energy_lower_bound": sum(row["confirmed_wasted_energy_lower_bound"] for row in subset),
            "monitor_seconds": sum(row["monitor_seconds"] for row in subset),
            "episode_wall_seconds": sum(row["episode_wall_seconds"] for row in subset),
            "per_seed": per_seed,
            "seed_loss_std": stdev(row["mission_loss_mean"] for row in per_seed) if len(per_seed) > 1 else None}
    return result


def run_dual_health(experiment: Path, *, seeds: tuple[int, ...] = (7,),
                    smoke: bool = True) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Specify distinct evaluation seeds")
    torch.set_num_threads(1)
    artifact, config = _selected(experiment)
    rows = []
    references = {}
    clean_counterfactuals = []
    cases = ("both_healthy", "r1_isolated", "r1_policy_damage", "difficult_healthy") if smoke else None
    for seed in seeds:
        reference = _reference(artifact, config, seed)
        references[str(seed)] = {name: {"score_mean": ref.score_mean, "samples": ref.samples}
                                 for name, ref in reference.by_difficulty.items()}
        split = "validation" if smoke else "held_out"
        for case in conditions(split, seed):
            if cases is not None and case.name not in cases:
                continue
            if case.damage_roles or case.observation_corruption:
                clean = replace(case, damage_roles=(), observation_corruption=())
                clean_result = _episode(clean, ARMS[0], artifact, config, seed,
                    reference=reference, split=split)
                clean_counterfactuals.append({"seed": seed, "case": case.name,
                    "clean_mission_loss": clean_result["mission_loss"],
                    "clean_restored": clean_result["restored"]})
            for arm in ARMS:
                rows.append(_episode(case, arm, artifact, config, seed,
                    reference=reference, split=split,
                    keep_trace=(case.name == "r1_policy_damage" and
                                                     arm.name in ("A_STANDARD_QMIX", "C_AI_HEALTH", "D_DUAL"))))
    summary = _summaries(rows)
    detections = {}
    for arm in ARMS:
        relevant = [row for row in rows if row["arm"] == arm.name]
        if not relevant:
            continue
        tp = fp = fn = tn = 0
        delays = []
        for row in relevant:
            case = next(item for item in conditions(row["split"], row["seed"]) if item.name == row["case"])
            for role in ROLES:
                positive = role in case.damage_roles + case.observation_corruption
                detected = role in row["detections"]
                tp += positive and detected
                fn += positive and not detected
                fp += not positive and detected
                tn += not positive and not detected
                if positive and detected:
                    delays.append(row["detections"][role] - case.variant.failure_time)
        detections[arm.name] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "detection_delay_mean": mean(delays) if delays else None}
    return {"label": "Phase 10A paired synthetic validation; no statistical superiority claim",
            "checkpoint": {"version": artifact.metadata.version, "sha256": artifact.digest,
                           "serialized_bytes": len(artifact.serialize())},
            "training_source": "frozen MATRA_INSPIRED_CAPACITY seed-7 validation-selected checkpoint",
            "calibration_split": "calibration", "validation_split": "validation",
            "test_split": "validation" if smoke else "held_out",
            "calibration": references, "seeds": seeds, "smoke": smoke,
            "clean_counterfactuals": clean_counterfactuals,
            "arms": [asdict(arm) for arm in ARMS], "summary": summary,
            "detection": detections, "episodes": rows,
            "assumptions": {"authority": "existing simulated permits and local action masks apply to all arms",
                "feedback": "completed/rejected command acknowledgements are sanitized after each step; no global reward or state enters a deployed policy",
                "missed_opportunity": "a NOOP with a locally known down task and legal non-NOOP is scored as zero progress, not proof of policy corruption",
                "operational_response": "local operational=1, known down task, legal relay -> deterministic relay choice; no remote-failure inference",
                "oracle": "offline comparator alone receives ground-truth AI fault labels; perfect detection does not guarantee optimal recovery response",
                "health_reference": "dedicated clean calibration episodes only; no validation or held-out threshold tuning",
                "checkpoint_overlap": "the frozen checkpoint was trained on the same five-UAV action schema; new held-out recipes are separate from this runner's calibration and validation cases, but not a new topology",
                "observation_boundary": "base environment local_view is an instantaneous directed projection; peer advertisements are delayed; MAR-F delivered reports are not yet the QMIX observation source",
                "wasted_energy": "confirmed lower bound only; route energy can enable later restoration",
                "significance": "descriptive small synthetic paired cases using one trained checkpoint; no independent failure probabilities or population significance"}}


def save_dual_health(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = [report["label"], f"checkpoint={report['checkpoint']['version']}",
             f"seeds={report['seeds']} smoke={report['smoke']}",
             "arm | restorations/episodes | mean mission loss | precision | recall | false positive rate"]
    for name, item in report["summary"].items():
        detection = report["detection"][name]
        lines.append(f"{name} | {item['restorations']}/{item['episodes']} | "
                     f"{item['mission_loss_mean']:.3f} | {detection['precision']} | "
                     f"{detection['recall']} | {detection['false_positive_rate']}")
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    trace = next((row for row in report["episodes"] if row["trace"] is not None and
                  row["arm"] == "D_DUAL"), None)
    if trace is not None:
        (output / "trace.json").write_text(json.dumps(trace, indent=2, allow_nan=False), encoding="utf-8")
    ai_trace = next((row for row in report["episodes"] if row["trace"] is not None and
                     row["arm"] == "C_AI_HEALTH"), None)
    if ai_trace is not None:
        (output / "trace-ai.json").write_text(json.dumps(ai_trace, indent=2, allow_nan=False), encoding="utf-8")
