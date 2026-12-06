"""Phase 10B paired synthetic AI-health diagnosis and response evaluation."""

from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from coheal.scenarios.dual_health_experiment import (
    Arm, Intervention, _episode, _reference, _selected, conditions,
)
from coheal.simulation.messages import MessageSettings


TRANSPORT = MessageSettings(delay=0.5, max_age=3)
ARMS = (
    Arm("raw_qmix"),
    Arm("ai_only", ai_monitor=True, reassignment=True,
        conservative_fallback=True, verified_alternative=True),
    Arm("operational_only", operational_response=True, dependency_selection=True),
    Arm("old_dual", operational_response=True, ai_monitor=True, reassignment=True,
        dependency_selection=True, conservative_fallback=True, verified_alternative=True),
    Arm("diagnosis_only", operational_response=True, ai_monitor=True, reassignment=True,
        dependency_selection=True, conservative_fallback=True, verified_alternative=True,
        diagnosis="conservative"),
    Arm("response_only", operational_response=True, ai_monitor=True,
        dependency_selection=True, diagnosis="phase09b", response="evaluated"),
    Arm("combined", operational_response=True, ai_monitor=True,
        dependency_selection=True, diagnosis="conservative", response="evaluated"),
    Arm("always_fallback", response="always_rule"),
    Arm("never_fallback", response="never"),
    Arm("random_alarm_calibrated", response="random", random_alarm_rate=0.),
    Arm("simple_rule", ai_monitor=True, rule_monitor=True, response="evaluated"),
    Arm("oracle_diagnostic", ai_monitor=True, oracle=True, response="evaluated"),
)


def cases(split: str, seed: int) -> tuple[Intervention, ...]:
    base = conditions(split, seed)
    by_name = {item.name: item for item in base}
    target = by_name["r1_policy_damage"]
    return (
        by_name["both_healthy"], by_name["r1_isolated"], target,
        by_name["both_policy_damage"], by_name["stale_telemetry"],
        by_name["difficult_healthy"], by_name["benign_distribution_shift"],
        replace(by_name["observation_corruption"], observation_style="task_up"),
        by_name["parameter_perturbation"],
        replace(target, name="no_authorized_alternative", authorized=False),
    )


def _score(rows: list[dict]) -> dict:
    by_arm = {}
    for name in sorted({row["arm"] for row in rows}):
        group = [row for row in rows if row["arm"] == name]
        seeds = sorted({row["training_seed"] for row in group})
        seed_means = [mean(row["mission_loss"] for row in group if row["training_seed"] == seed)
                      for seed in seeds]
        tp = fp = fn = tn = 0
        delays = []
        for row in group:
            labels = (row["fault_labels_offline"]["model_damage"]
                      + row["fault_labels_offline"]["observation_corruption"])
            for role in ("R1", "R2"):
                detected = role in row["detections"]
                positive = role in labels
                tp += positive and detected
                fp += not positive and detected
                fn += positive and not detected
                tn += not positive and not detected
                if positive and detected:
                    delays.append(row["detections"][role] - row["failure_time"])
        by_arm[name] = {
            "episodes": len(group), "restorations": sum(row["restored"] for row in group),
            "mission_loss_mean": mean(row["mission_loss"] for row in group),
            "training_seed_loss_means": dict(zip(map(str, seeds), seed_means)),
            "training_seed_loss_std": stdev(seed_means) if len(seed_means) > 1 else None,
            "restoration_delay_mean_successes_only": (mean(row["restoration_delay"] for row in group
                if row["restoration_delay"] is not None) if any(row["restored"] for row in group) else None),
            "detection_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "detection_precision": tp / (tp + fp) if tp + fp else None,
            "detection_recall": tp / (tp + fn) if tp + fn else None,
            "false_positive_rate": fp / (fp + tn) if fp + tn else None,
            "false_negative_rate": fn / (tp + fn) if tp + fn else None,
            "detection_delay_mean": mean(delays) if delays else None,
            "false_alarms": fp,
            "missed_faults": fn,
            "fallback_on_healthy_decisions": sum(row["fallback_on_healthy_decisions"] for row in group),
            "rejected_commands": sum(row["rejected_commands"] for row in group),
            "energy": sum(row["energy"] for row in group),
            "command_bytes": sum(row["communication_bytes"] for row in group),
            "telemetry_bytes": sum(row["telemetry_bytes"] for row in group),
            "ack_bytes": sum(row["ack_bytes"] for row in group),
            "health_report_bytes": sum(row["health_report_bytes"] for row in group),
            "monitor_cpu_seconds": sum(row["monitor_seconds"] for row in group),
            "unnecessary_intervention_rate": (sum(row["fallback_on_healthy_decisions"] for row in group)
                / sum(row["fallback_decisions"] for row in group)
                if sum(row["fallback_decisions"] for row in group) else None),
            "effective_damage_cases": sum(row["impairment_effective_vs_clean"] for row in group),
        }
    return by_arm


def run_health_causal(experiment: Path, *, training_seeds: tuple[int, ...] = (7, 19, 31),
                      held_seeds: tuple[int, ...] = (41, 53)) -> dict:
    """Freeze design before the new held-out split; no tuning on historical 7/19/31 cases."""
    torch.set_num_threads(1)
    if not training_seeds or not held_seeds or set(held_seeds) & {11, 13, 5, 23}:
        raise ValueError("Training and fresh evaluation seeds must be specified")
    rows, checkpoints, rates = [], {}, {}
    split_seeds = {"development": (11, 13), "calibration": (5,),
                   "validation": (23,), "new_held_out": held_seeds}
    for training_seed in training_seeds:
        artifact, config = _selected(experiment, training_seed)
        checkpoints[str(training_seed)] = {"digest": artifact.digest,
            "version": artifact.metadata.version}
        reference = _reference(artifact, config, 5, transport=TRANSPORT)
        calibration_rows = [_episode(case, ARMS[4], artifact, config, 5,
            reference=reference, split="calibration", transport=TRANSPORT)
            for case in cases("calibration", 5)]
        # Random alarms are sampled at each decision, so calibrate the same
        # per-role, per-decision incidence rather than an episode incidence.
        rate = (sum(len(row["detections"]) for row in calibration_rows)
                / (2 * sum(len(row["decisions"]) for row in calibration_rows)))
        rates[str(training_seed)] = rate
        active_arms = tuple(replace(arm, random_alarm_rate=rate)
            if arm.name == "random_alarm_calibrated" else arm for arm in ARMS)
        for split, seeds in split_seeds.items():
            if split == "calibration":
                continue
            for seed in seeds:
                recipe = "held_out" if split == "new_held_out" else "validation"
                for case in cases(recipe, seed):
                    clean = replace(case, damage_roles=(), observation_corruption=())
                    for arm in active_arms:
                        clean_result = (_episode(clean, arm, artifact, config, seed,
                            reference=reference, split=split, transport=TRANSPORT)
                            if case.damage_roles or case.observation_corruption else None)
                        row = _episode(case, arm, artifact, config, seed,
                            reference=reference, split=split, transport=TRANSPORT,
                            keep_trace=(split == "new_held_out" and seed == held_seeds[0]
                                and training_seed == training_seeds[0]
                                and case.name in ("r1_policy_damage", "no_authorized_alternative")
                                and arm.name in ("old_dual", "combined")))
                        row["training_seed"] = training_seed
                        row["clean_counterfactual_loss"] = (clean_result["mission_loss"]
                            if clean_result is not None else row["mission_loss"])
                        row["causal_damage_delta_vs_clean"] = (row["mission_loss"]
                            - row["clean_counterfactual_loss"])
                        row["impairment_effective_vs_clean"] = bool(
                            case.damage_roles or case.observation_corruption) and (
                            row["decisions"] != clean_result["decisions"] or
                            row["mission_loss"] != clean_result["mission_loss"])
                        rows.append(row)
    summary = {split: _score([row for row in rows if row["split"] == split])
               for split in split_seeds if split != "calibration"}
    paired = {}
    for split in summary:
        subset = [row for row in rows if row["split"] == split]
        baseline = {(row["training_seed"], row["seed"], row["case"]): row
                    for row in subset if row["arm"] == "operational_only"}
        paired[split] = {name: {
            "mission_loss_delta_vs_operational_mean": mean(row["mission_loss"]
                - baseline[(row["training_seed"], row["seed"], row["case"])]["mission_loss"]
                for row in subset if row["arm"] == name),
            "per_training_seed": {str(training_seed): mean(row["mission_loss"]
                - baseline[(row["training_seed"], row["seed"], row["case"])]["mission_loss"]
                for row in subset if row["arm"] == name and row["training_seed"] == training_seed)
                for training_seed in training_seeds}}
                for name in summary[split]}
    return {"label": "Phase 10B paired synthetic validation; descriptive, no superiority claim",
        "checkpoint_seeds": list(training_seeds), "checkpoints": checkpoints,
        "split_seeds": split_seeds, "transport": asdict(TRANSPORT),
        "arms": [asdict(arm) for arm in ARMS], "random_alarm_calibration_rates": rates,
        "summary": summary, "paired": paired,
        "episodes": rows,
        "limitations": ["Fixed five-UAV topology and synthetic faults; these checkpoints share the training family.",
            "Integrity checks detect parameter tampering but not all semantic policy or observation faults.",
            "Oracle is diagnostic only and sees injected labels; it is not deployable.",
            "Healthy versus damaged counterfactuals may both suffer underlying infrastructure loss.",
            "No population significance or real distributed authority is claimed."]}


def save_health_causal(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    lines = [report["label"], "split | arm | loss | restorations | false alarms | misses | energy"]
    for split, arms in report["summary"].items():
        for name, row in arms.items():
            lines.append(f"{split} | {name} | {row['mission_loss_mean']:.3f} | "
                f"{row['restorations']}/{row['episodes']} | {row['false_alarms']} | "
                f"{row['missed_faults']} | {row['energy']:.2f}")
    (output / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    traces = [row for row in report["episodes"] if row["trace"] is not None]
    (output / "traces.json").write_text(json.dumps(traces, indent=2, allow_nan=False), encoding="utf-8")
