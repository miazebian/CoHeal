"""Matched, multi-seed reward ablation on frozen synthetic scenario splits."""

import csv
from dataclasses import asdict, replace
import json
from math import isfinite
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

from coheal.learning.environment import RewardWeights
from coheal.learning.qmix import QMIXConfig
from coheal.learning.qmix_runner import evaluate, play, train
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.qmix_scenarios import SPLITS, scenario_split

METRICS = ("mission_loss", "recovery_time_seconds", "recovery_success", "return",
           "invalid_actions", "rejections", "energy", "communication_bytes",
           "horizon_capped_recovery_seconds", "noop_fraction", "legal_relay_noops",
           "advertisement_bytes", "conflicts")


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _summarize(rows: list[dict]) -> dict:
    return {key: mean(values) if (values := [float(row[key]) for row in rows
                                             if row[key] is not None]) else None
            for key in METRICS} | {"episodes": len(rows), "restored": sum(
                row["recovery_time_seconds"] is not None for row in rows
            )}


def _across_seeds(rows: list[dict]) -> dict:
    result = {}
    for key in (*METRICS, "restored"):
        values = [item[key] for item in rows if item[key] is not None]
        result[key] = {"mean": mean(values) if values else None,
                       "sd": stdev(values) if len(values) > 1 else None, "n": len(values)}
    return result


def run_validation(
    output: Path, *, seeds: tuple[int, ...], episodes: int, diversity: int,
    scenario_seed: int, config: QMIXConfig, reference_weights: RewardWeights,
    updates_per_episode: int = 1, validation_interval: int = 16,
    evaluation_seed: int = 101,
    outage_weights: tuple[float, ...] | None = None,
    benchmark: bool = False,
    observation_ablation: AdvertisementSettings | None = None,
) -> dict:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct training seeds")
    if observation_ablation is None and (not isfinite(reference_weights.outage) or reference_weights.outage <= 0):
        raise ValueError("The outage-aware arm needs positive outage weight")
    if outage_weights is not None and (not outage_weights or len(set(outage_weights)) != len(outage_weights)
                                       or any(not isfinite(value) or value < 0 for value in outage_weights)):
        raise ValueError("Sweep weights must be distinct, finite and nonnegative")
    suites = {split: scenario_split(split, diversity, scenario_seed, benchmark=benchmark) for split in SPLITS}
    for cases in suites.values():
        for case in cases:
            if case.variant.priced_routes:
                # Diagnostic witness only. The evaluated rule and random policies
                # still receive their normal local rows and masks.
                env = case.environment()
                masks = env.get_available_actions()
                done = False
                while not done:
                    _, _, done, masks = env.step({
                        "R1": 2 if masks["R1"][2] else 0,
                        "R2": 2 if masks["R2"][2] else 1 if masks["R2"][1] else 0,
                    })
                recovered = env.get_global_state()["trajectory"][-1]["mission_availability"] == 1
            else:
                recovered = play(case.environment(), "rule", evaluation_seed)[1]["recovery_success"]
            if (case.impossible_reason is None) != recovered:
                raise ValueError(f"Recovery classification failed witness check: {case.name}")
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    _write(output / "design.json", {
        "label": "SYNTHETIC VALIDATION DATA", "seeds": seeds, "episodes": episodes,
        "scenario_seed": scenario_seed, "suites": {split: [asdict(case) for case in cases]
                                                 for split, cases in suites.items()},
        "trainer": asdict(config), "reference_reward": asdict(reference_weights),
        "updates_per_episode": updates_per_episode, "validation_interval": validation_interval,
        "evaluation_seed": evaluation_seed,
        "benchmark": benchmark, "outage_weights": outage_weights,
        "observation_ablation": asdict(observation_ablation) if observation_ablation else None,
    })
    bins = {
        "recoverable": [case for case in suites["held_out"] if case.impossible_reason is None],
        "inherently_unrecoverable": [case for case in suites["held_out"] if case.impossible_reason],
    }
    for attribute in ("difficulty", "failure_category"):
        for case in suites["held_out"]:
            bins.setdefault(f"{attribute}:{getattr(case, attribute)}", []).append(case)
    individual = {}
    curves = []
    arms = (("original", 0), ("outage_aware", reference_weights.outage)) if outage_weights is None else tuple(
        (f"outage-{weight:g}", weight) for weight in outage_weights
    )
    if observation_ablation is not None:
        arms = (("legacy_observation", reference_weights.outage), ("resource_aware", reference_weights.outage))
    for arm, weight in arms:
        reward = replace(reference_weights, outage=weight)
        individual[arm] = {}
        for seed in seeds:
            directory = output / arm / f"seed-{seed}"
            trained = train(directory, episodes, seed, config, scenarios=suites["train"],
                            validation=suites["validation"], weights=reward,
                            updates_per_episode=updates_per_episode,
                            validation_interval=validation_interval,
                            resource_aware=arm == "resource_aware", advertisements=observation_ablation)
            report = evaluate(directory / "model.pt", evaluation_seed, scenarios=suites["held_out"],
                              weights=reference_weights)
            _write(directory / "held-out.json", report)
            groups = {}
            for method in ("qmix", "rule", "random"):
                groups[method] = {}
                for category, cases in bins.items():
                    records = [report["scenarios"][case.name][method] for case in cases]
                    groups[method][category] = _summarize(records)
                groups[method]["action_counts"] = {
                    role: {action: sum(case[method]["action_counts"][role][action]
                                       for case in report["scenarios"].values())
                           for action in ("NOOP", "ACTIVATE_ROUTE", "ASSIGN_RELAY", "REASSIGN_TASK")}
                    for role in ("R1", "R2")
                }
            individual[arm][str(seed)] = {
                "updates": trained["updates"], "training_seconds": trained["runtime_seconds"],
                "held_out": groups,
            }
            logged = [json.loads(line) for line in (directory / "training.jsonl").read_text(
                encoding="utf-8").splitlines()]
            previous = 0
            for entry in trained["validation_curve"]:
                end = entry["episode"]
                window = logged[previous:end]
                losses = [row["loss"] for row in window if row["loss"] is not None]
                validation_rows = [row for case, row in entry["cases"].items() if any(
                    spec.name == case and spec.impossible_reason is None for spec in suites["validation"]
                )]
                curves.append({
                    "arm": arm, "seed": seed, "episode": end,
                    "training_loss": mean(losses) if losses else None,
                    "training_return": mean(row["return"] for row in window),
                    "validation_mission_loss": mean(row["mission_loss"] for row in validation_rows),
                    "validation_success": mean(row["recovery_success"] for row in validation_rows),
                    "epsilon": window[-1]["epsilon"],
                })
                previous = end
    aggregate = {
        arm: {method: {group: _across_seeds([run["held_out"][method][group] for run in runs.values()])
                       for group in bins}
              for method in ("qmix", "rule", "random")}
        for arm, runs in individual.items()
    }
    with (output / "learning-curves.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(curves[0]))
        writer.writeheader()
        writer.writerows(curves)
    result = {"label": "SYNTHETIC VALIDATION DATA", "individual": individual,
              "aggregate": aggregate, "learning_curves": curves,
              "runtime_seconds": perf_counter() - start}
    _write(output / "summary.json", result)
    return result
