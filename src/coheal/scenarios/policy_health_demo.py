"""Deterministic Phase 09B monitoring experiment (synthetic validation only)."""

from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import torch

from coheal.learning.health import (
    AIHealth, DecisionEvidence, DifficultyReference, EvidenceState, FrozenHealthReference,
    HealthAwareController, MonitorConfig, PolicyHealthMonitor, ResponseMode,
)
from coheal.learning.policies import rule_based_action
from coheal.learning.policy_artifact import PolicyMetadata, RecoveryPolicyArtifact


def _selected(experiment: Path) -> tuple[Path, dict]:
    run = experiment / "MATRA_INSPIRED_CAPACITY" / "seed-7"
    history = json.loads((run / "history.json").read_text(encoding="utf-8"))
    row = next(item for item in history["history"] if item["episode"] == history["selected_episode"])
    return run / row["checkpoint"], row


def _evidence(kind: str) -> tuple[DecisionEvidence, ...]:
    rows = []
    for index in range(6):
        difficulty = "hard" if kind == "difficult" else "easy"
        observation = (2., 2.) if difficulty == "hard" else (0., 0.)
        kwargs = {}
        if kind in ("weight_corruption", "observation_corruption"):
            kwargs = {"rejected": True}
        if kind in ("distribution_shift_reliable", "environment_shift"):
            observation = (5., 5.)
        valid, age, outcome = True, 0., EvidenceState.CONFIRMED
        if kind == "stale_telemetry":
            age = 5.
        if kind == "infrastructure_unavailable":
            outcome = EvidenceState.UNKNOWN
        progress = (.2 if difficulty == "hard" else
                    1. if kind in ("healthy", "distribution_shift_reliable") else 0.)
        rows.append(DecisionEvidence(index, observation, valid, age, outcome,
                                     task_completed=progress == 1, recovery_progress=progress,
                                     energy=1 if progress else 2, communication_bytes=16,
                                     difficulty=difficulty, **kwargs))
    return tuple(rows)


def _run_case(name: str, reference: FrozenHealthReference, mode: ResponseMode,
              *, monitoring: bool = True) -> dict:
    monitor = PolicyHealthMonitor(reference, MonitorConfig(
        window_size=6, minimum_samples=3, degradation_margin=.25,
        degraded_hysteresis=2, healthy_hysteresis=2, maximum_observation_age=2,
        drift_threshold=2.5,
    ))
    learned = lambda observation, mask: 1
    controller = HealthAwareController(learned, rule_based_action, mode)
    trace = []
    for item in _evidence(name):
        assessment = monitor.observe(item) if monitoring else None
        mask = (True, False, True, False) if item.outcome == EvidenceState.CONFIRMED else (True, False, False, False)
        decision = (controller.select(item.observation, mask, assessment) if assessment else
                    type("Unmonitored", (), {"action": learned(item.observation, mask) if mask[1] else 0,
                                             "source": "learned", "trigger": None})())
        trace.append({"time": item.timestamp, "evidence": asdict(item),
                      "assessment": assessment.to_dict() if assessment else None,
                      "selected_action": decision.action,
                      "decision_source": decision.source, "policy_switch": decision.trigger})
    degraded_at = next((row["time"] for row in trace
                        if row["assessment"] is not None
                        and row["assessment"]["state"] == AIHealth.DEGRADED.value), None)
    outcomes = _evidence(name)
    successes = sum(item.task_completed for item in outcomes)
    return {"name": name, "mode": mode.value, "trace": trace,
            "final_health": trace[-1]["assessment"]["state"] if monitoring else "UNMONITORED",
            "detected_at": degraded_at,
            "fallback_activations": sum(row["decision_source"] == "fallback" for row in trace),
            "unknown_frequency": (sum(row["assessment"]["state"] == "UNKNOWN" for row in trace
                                      if row["assessment"] is not None) / len(trace) if monitoring else None),
            "mission_loss": len(outcomes) - successes,
            "recovery_success": successes > 0,
            "energy": sum((item.energy or 0) for item in outcomes),
            "communication_bytes": sum((item.communication_bytes or 0) for item in outcomes),
            "rejections": sum(item.rejected for item in outcomes)}


def run_health_demo(experiment: Path, output: Path) -> dict:
    start = perf_counter()
    checkpoint, selected = _selected(experiment)
    config = json.loads(checkpoint.with_name("config.json").read_text(encoding="utf-8"))
    version = f"capacity-seed7-episode{selected['episode']}"
    artifact = RecoveryPolicyArtifact.from_checkpoint(checkpoint, version)
    expected = PolicyMetadata.from_config(config, version)
    clean = artifact.load(expected)
    corrupted = artifact.load(expected)
    with torch.no_grad():
        first = next(corrupted.parameters())
        first.add_(torch.full_like(first, .5))
    different = any(not torch.equal(left, right) for left, right in
                    zip(clean.parameters(), corrupted.parameters()))
    restored = artifact.load(expected)
    restoration_exact = all(torch.equal(left, right) for left, right in
                            zip(clean.parameters(), restored.parameters()))
    reference = FrozenHealthReference(version, artifact.digest, "validation", {
        "easy": DifficultyReference(.8, .15, (0., 0.), (1., 1.), 24),
        "hard": DifficultyReference(.2, .2, (2., 2.), (1., 1.), 12),
    })
    cases = {}
    for name in ("healthy", "weight_corruption", "observation_corruption", "stale_telemetry",
                 "environment_shift", "difficult", "distribution_shift_reliable",
                 "infrastructure_unavailable"):
        modes = (ResponseMode.MONITOR_ONLY,) if name != "weight_corruption" else (
            ResponseMode.MONITOR_ONLY, ResponseMode.CONSERVATIVE_FALLBACK)
        for mode in modes:
            key = name if len(modes) == 1 else f"{name}:{mode.value.lower()}"
            cases[key] = _run_case(name, reference, mode)
    cases["weight_corruption:no_monitoring"] = _run_case(
        "weight_corruption", reference, ResponseMode.MONITOR_ONLY, monitoring=False)
    cases["checkpoint_restoration"] = _run_case("healthy", reference, ResponseMode.MONITOR_ONLY)
    degraded = {"weight_corruption:monitor_only", "weight_corruption:conservative_fallback"}
    detections = sum(cases[key]["detected_at"] is not None for key in degraded)
    controls = ["healthy", "difficult", "distribution_shift_reliable", "checkpoint_restoration"]
    false_alarms = sum(cases[key]["detected_at"] is not None for key in controls)
    result = {
        "label": "SYNTHETIC CONTROLLED VALIDATION; not an empirical effectiveness result",
        "reference": {"policy_version": version, "artifact_sha256": artifact.digest,
                      "selected_episode": selected["episode"], "calibration_split": "validation",
                      "calibration_note": "declared Phase 09B fixture; held-out outcomes were not used"},
        "mechanisms": {"weight_corruption": "post-load parameter perturbation",
                       "observation_corruption": "input corruption",
                       "stale_telemetry": "freshness failure",
                       "environment_shift": "shift plus poor outcomes",
                       "distribution_shift_reliable": "shift with reliable outcomes",
                       "difficult": "difficulty-adjusted valid case",
                       "infrastructure_unavailable": "unverified prerequisite outcome"},
        "checkpoint_restoration": {"perturbation_changed_parameters": different,
                                   "clean_reload_exact": restoration_exact,
                                   "behavioral_health_after_reload": "UNKNOWN",
                                   "note": "integrity/restoration does not prove decision quality or repair shift"},
        "cases": cases,
        "summary": {"labeled_degraded_cases": len(degraded), "detections": detections,
                    "detection_rate": detections / len(degraded), "false_alarms": false_alarms,
                    "false_alarm_rate": false_alarms / len(controls),
                    "detection_delays": {key: cases[key]["detected_at"] for key in degraded},
                    "causal_attribution_excluded": ["observation_corruption", "environment_shift",
                                                    "stale_telemetry", "infrastructure_unavailable"],
                    "monitoring_effectiveness_separate_from_fallback": True},
        "limitations": ["Small deterministic synthetic evidence family",
                        "No claim that synthetic decision traces estimate field probabilities",
                        "Fallback outcomes require scenario-specific end-to-end evaluation",
                        "Global simulator state is not an input to PolicyHealthMonitor"],
        "runtime_seconds": perf_counter() - start,
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    lines = [result["label"], f"Reference: {version} {artifact.digest}"]
    lines.extend(f"{key}: {row['final_health']} detected={row['detected_at']} fallback={row['fallback_activations']}"
                 for key, row in cases.items())
    (output / "trace.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result
