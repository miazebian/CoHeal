"""Offline Phase 10C opportunity audit. No oracle result enters a controller."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean

import torch

from coheal.learning.observation import ROLES, bind
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.dual_health_experiment import Arm, _episode, _reference, _selected
from coheal.scenarios.health_causal_experiment import ARMS, TRANSPORT, cases
from coheal.scenarios.learning_demo import make_learning_environment
from coheal.simulation.search import search_recovery
from coheal.simulation.messages import MessageSettings


def _environment(case, config, transport=TRANSPORT):
    return make_learning_environment(variant=case.variant, resource_aware=True,
        advertisements=AdvertisementSettings(**config["advertisements"]),
        telemetry=transport, authorized=case.authorized)


def replay_branch(case, config, decisions, *, index=None, role=None, action=None):
    """Replay a joint-action prefix and replace one decision, then hold its suffix fixed."""
    env = _environment(case, config)
    chosen_mask = None
    for tick, pair in enumerate(decisions):
        selected = dict(zip(ROLES, pair))
        if tick == index:
            chosen_mask = env.get_available_actions()[role]
            if not chosen_mask[action]:
                return {"feasible": False, "mask": chosen_mask}
            selected[role] = action
        env.step(selected)
    final = env.get_global_state()
    return {"feasible": True, "mask": chosen_mask,
        "mission_loss": final["mission_loss"],
        "restored": final["trajectory"][-1]["mission_availability"] == 1,
        "events": final["events"]}


def replay_schedule(case, config, decisions, replacements, *, transport=TRANSPORT):
    """Replay several explicit joint-decision replacements with actual timed effects."""
    env = _environment(case, config, transport)
    for tick, pair in enumerate(decisions):
        selected = dict(zip(ROLES, pair))
        for role, action in replacements.get(tick, {}).items():
            if not env.get_available_actions()[role][action]:
                return {"feasible": False, "blocked_at": tick, "role": role, "action": action}
            selected[role] = action
        env.step(selected)
    state = env.get_global_state()
    return {"feasible": True, "mission_loss": state["mission_loss"],
            "restored": state["trajectory"][-1]["mission_availability"] == 1,
            "events": state["events"]}


def physical_headroom(case, config):
    """Finite untimed action search after the injected infrastructure failure."""
    env = _environment(case, config)
    while env.get_global_state(include_history=False)["time"] < case.variant.failure_time:
        env.step({"R1": 0, "R2": 0})
    state = env.get_global_state(include_history=False)["snapshot"]
    blocked = frozenset(task for task in state.services if not state.service_up(task))
    if not blocked:
        return {"status": "NO_BLOCKED_TASKS", "witness": [], "explored": 0, "reasons": []}
    actions = tuple(bind(action, state, role) for role in ROLES for action in env._catalog[role])
    result = search_recovery(state, actions, blocked_tasks=blocked,
                             max_depth=8, max_states=1000, model_complete=True)
    return {"status": result.status.value,
        "witness": [event.action_id for event in result.witness],
        "explored": result.explored_states, "reasons": list(result.reasons)}


def _rank(q, mask):
    return sorted((i for i, legal in enumerate(mask) if legal), key=lambda i: (-q[i], i))


def mechanism_controls(experiment: Path) -> list[dict]:
    """Predeclared mechanism checks; excluded from held-out performance claims."""
    artifact, config = _selected(experiment, 7)
    delayed = MessageSettings(delay=2, max_age=4)
    reference = _reference(artifact, config, 5, transport=delayed)
    source = {case.name: case for case in cases("held_out", 41)}
    controls = []
    for label, case in (("positive_route_bias", source["parameter_perturbation"]),
                        ("negative_missing_telemetry", source["stale_telemetry"]),
                        ("negative_unauthorized_peer", source["no_authorized_alternative"])):
        rows = {}
        for arm in (next(item for item in ARMS if item.name == "raw_qmix"),
                    next(item for item in ARMS if item.name == "operational_only"),
                    next(item for item in ARMS if item.name == "combined"),
                    Arm(
                        "ai_without_operational_override", ai_monitor=True,
                        diagnosis="conservative", response="evaluated")):
            result = _episode(case, arm, artifact, config, 41, reference=reference,
                split="control", transport=delayed, keep_trace=True)
            rows[arm.name] = {"loss": result["mission_loss"], "restored": result["restored"],
                "decisions": result["decisions"], "detections": result["detections"],
                "decision_sources": result["decision_sources"],
                "masks": [step["masks"] for step in result["trace"]]}
        controls.append({"name": label, "description": (
            "Delayed telemetry makes integrity evidence available before the first task-feasible decision"
            if label == "positive_route_bias" else
            "Control with no delivered task information" if label == "negative_missing_telemetry"
            else "Control with no authorized peer takeover"), "arms": rows})
        if label == "positive_route_bias":
            raw_decisions = rows["raw_qmix"]["decisions"]
            delegated = replay_schedule(case, config, raw_decisions,
                {3: {"R1": 3}, 6: {"R2": 2}}, transport=delayed)
            controls[-1]["offline_authorized_delegation_witness"] = {
                "feasible": delegated["feasible"],
                "mission_loss": delegated.get("mission_loss"),
                "restored": delegated.get("restored"),
                "replacements": {3: {"R1": 3}, 6: {"R2": 2}}}
    return controls


def audit(experiment: Path, source_report: Path, *, branch_limit: int = 10000) -> dict:
    if branch_limit < 1:
        raise ValueError("branch_limit must be positive")
    torch.set_num_threads(1)
    original = json.loads(source_report.read_text(encoding="utf-8"))
    rows = [row for row in original["episodes"] if row["split"] == "new_held_out"]
    if len(rows) != 60 * len(ARMS):
        raise ValueError("Expected the frozen Phase 10B held-out episode set")
    arm_lookup = {arm.name: arm for arm in ARMS}
    cache, records, physical, branches = {}, [], {}, []
    for training_seed in original["checkpoint_seeds"]:
        artifact, config = _selected(experiment, training_seed)
        reference = _reference(artifact, config, 5, transport=TRANSPORT)
        cache[training_seed] = (artifact, config, reference)
    for row in rows:
        artifact, config, reference = cache[row["training_seed"]]
        case = next(case for case in cases("held_out", row["seed"])
                    if case.name == row["case"])
        arm = arm_lookup[row["arm"]]
        if arm.name == "random_alarm_calibrated":
            arm = replace(arm, random_alarm_rate=original["random_alarm_calibration_rates"][str(row["training_seed"])])
        replay = _episode(case, arm, artifact, config, row["seed"],
            reference=reference, split="new_held_out", transport=TRANSPORT,
            keep_trace=True)
        if ([list(pair) for pair in replay["decisions"]] != row["decisions"]
                or replay["mission_loss"] != row["mission_loss"]):
            raise AssertionError(f"Frozen Phase 10B trajectory did not replay: {row['training_seed']} "
                                 f"{row['seed']} {row['case']} {row['arm']}")
        key = (row["seed"], case.name)
        if key not in physical:
            physical[key] = physical_headroom(case, config)
        impaired = bool(case.damage_roles or case.observation_corruption)
        clean = None
        if impaired:
            clean = _episode(replace(case, damage_roles=(), observation_corruption=()),
                arm, artifact, config, row["seed"], reference=reference,
                split="new_held_out", transport=TRANSPORT, keep_trace=True)
        steps = []
        for tick, item in enumerate(replay["trace"]):
            q_change, action_change, rank_change = {}, {}, {}
            if clean is not None:
                other = clean["trace"][tick]
                for role in ROLES:
                    q_change[role] = any(abs(a-b) > 1e-7 for a,b in zip(
                        item["q_values"][role], other["q_values"][role]))
                    rank_change[role] = (_rank(item["q_values"][role], item["masks"][role])
                                         != _rank(other["q_values"][role], other["masks"][role]))
                    action_change[role] = item["actions"][role] != other["actions"][role]
            steps.append({"decision_time": tick, "original_action": item["actions"],
                "local_observation": item["observations"], "local_mask": item["masks"],
                "q_values": item["q_values"], "health": item["health_before"],
                "response_source": item["sources"], "executed_events": item["events"],
                "mission_loss_after": item["mission_loss"],
                "q_changed_vs_clean": q_change, "q_rank_changed_vs_clean": rank_change,
                "action_changed_vs_clean": action_change})
        records.append({"training_seed": row["training_seed"], "evaluation_seed": row["seed"],
            "case": case.name, "arm": arm.name, "infrastructure": asdict(case.variant),
            "ai_intervention": row["fault_labels_offline"],
            "restored": row["restored"], "restoration_delay": row["restoration_delay"],
            "mission_loss": row["mission_loss"], "clean_loss_same_arm": row["clean_counterfactual_loss"],
            "decision_difference": bool(clean and row["decisions"] !=
                                        [list(pair) for pair in clean["decisions"]]),
            "q_rank_difference": any(any(step["q_rank_changed_vs_clean"].values()) for step in steps),
            "physical_search": physical[key], "steps": steps})
    # One-decision controlled branches from the exact same pre-decision state.
    # The suffix is fixed; these are witnesses or lower bounds, not a full optimum.
    for record in records:
        if record["arm"] not in ("operational_only", "combined"):
            continue
        _, config, _ = cache[record["training_seed"]]
        case = next(case for case in cases("held_out", record["evaluation_seed"])
                    if case.name == record["case"])
        decisions = [tuple(step["original_action"][role] for role in ROLES)
                     for step in record["steps"]]
        best = record["mission_loss"]
        witness = None
        for tick, step in enumerate(record["steps"]):
            if (record["arm"] == "combined" and
                    not any(state == "DEGRADED" for state in step["health"].values())):
                continue
            for role in ROLES:
                if record["arm"] == "combined" and step["health"][role] != "DEGRADED":
                    continue
                for action, legal in enumerate(step["local_mask"][role]):
                    if not legal or action == step["original_action"][role]:
                        continue
                    if len(branches) >= branch_limit:
                        break
                    outcome = replay_branch(case, config, decisions,
                        index=tick, role=role, action=action)
                    branches.append({"training_seed": record["training_seed"],
                        "evaluation_seed": record["evaluation_seed"], "case": case.name,
                        "arm": record["arm"],
                        "decision_time": tick, "role": role, "alternative": action,
                        "baseline_loss": record["mission_loss"],
                        "alternative_loss": outcome.get("mission_loss"),
                        "feasible": outcome["feasible"]})
                    if outcome["feasible"] and outcome["mission_loss"] < best:
                        best = outcome["mission_loss"]
                        witness = {"decision_time": tick, "role": role, "action": action}
        record["best_one_step_fixed_suffix_loss"] = best
        record["one_step_witness"] = witness
    op = [record for record in records if record["arm"] == "operational_only"]
    for record in op:
        if record["restored"] or record["physical_search"]["status"] != "RECOVERABLE":
            continue
        _, config, _ = cache[record["training_seed"]]
        case = next(case for case in cases("held_out", record["evaluation_seed"])
                    if case.name == record["case"])
        env = _environment(case, config)
        catalog = {action.action_id: (role, index) for role in ROLES
                   for index, action in enumerate(env._catalog[role], 1)}
        witness = [catalog[name] for name in record["physical_search"]["witness"]]
        decisions = [tuple(step["original_action"][role] for role in ROLES)
                     for step in record["steps"]]
        best = None
        schedule = None
        from itertools import combinations
        for ticks in combinations(range(len(decisions)), len(witness)):
            replacements = {tick: {role: action} for tick, (role, action) in zip(ticks, witness)}
            result = replay_schedule(case, config, decisions, replacements)
            if result["feasible"] and (best is None or result["mission_loss"] < best):
                best, schedule = result["mission_loss"], replacements
        record["timed_physical_witness_loss"] = best
        record["timed_physical_witness_schedule"] = schedule
    impaired = [record for record in records if record["arm"] == "combined"
                and (record["ai_intervention"]["model_damage"]
                     or record["ai_intervention"]["observation_corruption"])]
    return {"label": "Phase 10C offline opportunity audit; no deployable oracle",
        "source": str(source_report), "records": records, "branches": branches,
        "mechanism_controls": mechanism_controls(experiment),
        "summary": {"held_out_episodes": len(rows), "independent_training_checkpoints": 3,
            "operational_only_episodes": len(op),
            "operational_only_unrestored": sum(not item["restored"] for item in op),
            "physical_recoverable_unrestored": sum(not item["restored"] and
                item["physical_search"]["status"] == "RECOVERABLE" for item in op),
            "timed_witness_recoverable_unrestored": sum(not item["restored"] and
                item.get("timed_physical_witness_loss") is not None and
                item["timed_physical_witness_loss"] < item["mission_loss"] for item in op),
            "timed_witness_gap_unrestored": sum(item["mission_loss"] - item["timed_physical_witness_loss"]
                for item in op if not item["restored"] and item.get("timed_physical_witness_loss") is not None),
            "one_step_improvable": sum(item["best_one_step_fixed_suffix_loss"] < item["mission_loss"] for item in op),
            "one_step_gap_total": sum(item["mission_loss"] - item["best_one_step_fixed_suffix_loss"] for item in op),
            "impaired_combined_cases": len(impaired),
            "impaired_combined_decision_changes": sum(item["decision_difference"] for item in impaired),
            "impaired_combined_q_rank_changes": sum(item["q_rank_difference"] for item in impaired),
            "impaired_combined_mission_changes": sum(item["mission_loss"] != item["clean_loss_same_arm"] for item in impaired),
            "combined_alarm_episodes": sum(any(step["health"][role] == "DEGRADED"
                for step in item["steps"] for role in ROLES) for item in impaired),
            "combined_one_step_improvable_at_alarm": sum(
                item["best_one_step_fixed_suffix_loss"] < item["mission_loss"] for item in impaired),
            "combined_one_step_gap_at_alarm_total": sum(
                item["mission_loss"] - item["best_one_step_fixed_suffix_loss"] for item in impaired),
            "bounded_search_complete": len(branches) < branch_limit,
            "limitations": "Physical BFS is untimed; one-step fixed-suffix branches do not prove timed optimality."
        }}


def save_audit(report: dict, output: Path):
    output.mkdir(parents=True, exist_ok=False)
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    summary = report["summary"]
    lines = [report["label"], *(f"{key}: {value}" for key, value in summary.items())]
    (output / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    opportunities = [{key: record[key] for key in (
        "training_seed", "evaluation_seed", "case", "arm", "restored",
        "restoration_delay", "mission_loss", "clean_loss_same_arm",
        "decision_difference", "q_rank_difference", "physical_search")}
        | {"best_one_step_fixed_suffix_loss": record.get("best_one_step_fixed_suffix_loss"),
           "one_step_witness": record.get("one_step_witness"),
           "timed_physical_witness_loss": record.get("timed_physical_witness_loss"),
           "timed_physical_witness_schedule": record.get("timed_physical_witness_schedule")}
        for record in report["records"] if record["arm"] == "operational_only" or
        (record["arm"] == "combined" and
         (record["ai_intervention"]["model_damage"] or
          record["ai_intervention"]["observation_corruption"]))]
    (output / "opportunity_table.json").write_text(
        json.dumps(opportunities, indent=2, allow_nan=False), encoding="utf-8")
    named = (("stale_telemetry", "operational_only"),
             ("difficult_healthy", "operational_only"),
             ("r1_isolated", "operational_only"),
             ("parameter_perturbation", "combined"),
             ("observation_corruption", "combined"))
    representatives = [next(record for record in report["records"]
        if record["case"] == case and record["arm"] == arm and
        (record["training_seed"] == 31 if case in ("difficult_healthy", "r1_isolated")
         else record["training_seed"] == 7) and record["evaluation_seed"] ==
        (53 if case == "r1_isolated" else 41)) for case, arm in named]
    (output / "representative_traces.json").write_text(json.dumps({
        "episodes": representatives, "mechanism_controls": report["mechanism_controls"]},
        indent=2, allow_nan=False), encoding="utf-8")
