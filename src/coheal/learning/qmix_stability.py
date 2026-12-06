"""Matched QMIX stability experiment using a previously frozen CoHeal design."""

from collections import Counter
from dataclasses import asdict, replace
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from coheal.learning.environment import ACTIONS, ROLES, RewardWeights
from coheal.learning.qmix import QMIX, QMIXConfig
from coheal.learning.qmix_diagnostics import audit_batch, fixed_cases
from coheal.learning.qmix_runner import central_features, evaluate, play
from coheal.learning.replay import EpisodeReplay
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.learning_demo import LearningVariant
from coheal.scenarios.qmix_scenarios import Scenario


CHECKPOINTS = (64, 128, 256, 300, 600, 900, 1200)
SEEDS = (7, 19, 31)


def configurations() -> tuple[dict[str, QMIXConfig], dict[str, QMIXConfig]]:
    current = QMIXConfig()
    inspired = replace(current, learning_rate=.0001, target_tau=.05, loss="mse", epsilon_decay=.996)
    return (
        {"CURRENT_COHEAL": current, "MATRA_INSPIRED_TRAINING": inspired,
         "MATRA_INSPIRED_CAPACITY": replace(inspired, agent_hidden=128, mixer_hidden=64)},
        {"soft_targets": replace(current, target_tau=.05),
         "mse": replace(current, loss="mse"), "multiplicative_epsilon": replace(current, epsilon_decay=.996),
         "lower_learning_rate": replace(current, learning_rate=.0001)},
    )


def select_checkpoint(history: list[dict]) -> dict:
    """Select by validation success, then mission loss, then earlier checkpoint."""
    return min(history, key=lambda row: (-row["validation_successes"], row["validation_loss"], row["episode"]))


def regressions(history: list[dict]) -> list[dict]:
    return [
        {"probe": name, "from": previous["episode"], "to": current["episode"]}
        for previous, current in zip(history, history[1:])
        for name, before in previous["probes"].items()
        if before["recovery_success"] and not current["probes"][name]["recovery_success"]
    ]


def _write(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _run(directory: Path, config: QMIXConfig, episodes: int, seed: int,
         suites: dict, options: dict, evaluation_seed: int, *, held_out: bool) -> dict:
    directory.mkdir(parents=True)
    torch.manual_seed(seed)
    reference = suites["train"][0].environment(**options)
    state_fields = tuple(central_features(reference, reference.get_global_state()))
    dims = (len(reference.observation_fields), len(state_fields), len(ACTIONS), len(ROLES))
    learner = QMIX(*dims, config)
    replay = EpisodeReplay(config.replay_size, seed)
    checkpoints = set(CHECKPOINTS) | {episodes}
    probe_cases = {**fixed_cases(), "seed_reconstruction": Scenario(
        "seed_reconstruction", True, LearningVariant(horizon=9),
    )}
    history = []
    interactions = 0
    contents: list[str] = []
    start = perf_counter()
    diagnostic_seconds = 0.0
    _write(directory / "config.json", {
        "format": 1, "config": asdict(config), "dimensions": dims, "observation_fields": reference.observation_fields,
        "state_fields": state_fields, "roles": ROLES, "actions": ACTIONS, "seed": seed,
        "resource_aware": options["resource_aware"],
        "advertisements": asdict(options["advertisements"]) if options["advertisements"] else None,
        "torch_version": str(torch.__version__), "reward_weights": asdict(RewardWeights()),
        "training_scenarios": [case.name for case in suites["train"]],
    })
    with (directory / "training.jsonl").open("w", encoding="utf-8") as log:
        for episode in range(1, episodes + 1):
            case = suites["train"][(episode - 1) % len(suites["train"])]
            epsilon = config.epsilon(episode - 1)
            record, metrics = play(case.environment(**options), "qmix", seed + 2 * (episode - 1),
                                   network=learner.agent, epsilon=epsilon, record=True)
            interactions += len(record.transitions)
            replay.append(replace(record, label=case.name))
            contents.append(case.name)
            if len(contents) > config.replay_size:
                del contents[0]
            loss = learner.train_batch(replay.sample(config.batch_size)) if len(replay) >= config.batch_size else None
            row = {
                "episode": episode, "case": case.name, "epsilon": epsilon, "environment_steps": interactions,
                "optimizer_updates": learner.updates, "loss": loss, "gradient_norm_pre_clip": learner.last_gradient_norm,
                "target_update": learner.last_target_update, "replay_sample": replay.last_sample_labels, **metrics,
            }
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if episode not in checkpoints:
                continue
            audit_start = perf_counter()
            checkpoint = directory / f"checkpoint-{episode}.pt"
            torch.save({"format": 1, "agent": learner.agent.state_dict(), "mixer": learner.mixer.state_dict()}, checkpoint)
            validation = {
                spec.name: play(spec.environment(**options), "qmix", evaluation_seed, network=learner.agent)[1]
                for spec in suites["validation"]
            }
            recoverable = [validation[spec.name] for spec in suites["validation"] if not spec.impossible_reason]
            probe_reports = {}
            for name, spec in probe_cases.items():
                trace, report = play(spec.environment(**options), "qmix", evaluation_seed, network=learner.agent,
                                     record=True, include_trace=True, terminal_at_horizon=name == "one_step")
                report["td"] = audit_batch(learner, trace)
                probe_reports[name] = report
            audit = {
                "episode": episode, "checkpoint": checkpoint.name, "environment_steps": interactions,
                "optimizer_updates": learner.updates, "epsilon": epsilon, "validation": validation,
                "validation_successes": sum(item["recovery_success"] for item in recoverable),
                "validation_loss": mean(item["mission_loss"] for item in recoverable),
                "probes": probe_reports, "replay_composition": dict(Counter(contents)),
            }
            history.append(audit)
            _write(directory / f"probe-{episode}.json", audit)
            diagnostic_seconds += perf_counter() - audit_start
    training_seconds = perf_counter() - start - diagnostic_seconds
    selected = select_checkpoint(history)
    summary = {
        "environment_steps": interactions, "optimizer_updates": learner.updates, "training_seconds": training_seconds,
        "checkpoint_diagnostics_seconds": diagnostic_seconds, "selected_episode": selected["episode"],
        "regressions": regressions(history),
        "history": [{**{key: row[key] for key in (
            "episode", "checkpoint", "environment_steps", "optimizer_updates", "epsilon",
            "validation_successes", "validation_loss", "replay_composition",
        )}, "probes": {key: value["recovery_success"] for key, value in row["probes"].items()}}
                    for row in history],
    }
    if held_out:
        report = evaluate(directory / selected["checkpoint"], evaluation_seed, scenarios=suites["held_out"])
        _write(directory / "held-out.json", report)
        summary["held_out"] = {
            method: {
                category: _metrics([report["scenarios"][case.name][method] for case in suites["held_out"]
                                    if bool(case.impossible_reason) == (category == "blocked")])
                for category in ("recoverable", "blocked")
            }
            for method in ("qmix", "rule", "random")
        }
    _write(directory / "history.json", summary)
    return summary


def _metrics(rows: list[dict]) -> dict:
    fields = ("mission_loss", "horizon_capped_recovery_seconds", "noop_fraction",
              "energy", "communication_bytes", "invalid_actions", "rejections", "conflicts", "invalidated_actions")
    return {
        "cases": len(rows), "restored": sum(row["recovery_success"] for row in rows),
        **{field: mean(row[field] for row in rows) if rows else None for field in fields},
    }


def regression_windows(output: Path, result: dict) -> list[dict]:
    """Describe checkpoint windows with aligned-prefix utility comparisons."""
    windows = []
    for arm, runs in result["primary"].items():
        for seed, run in runs.items():
            directory = output / arm / f"seed-{seed}"
            training = [json.loads(line) for line in (directory / "training.jsonl").read_text(
                encoding="utf-8").splitlines()]
            for earlier, later in zip(run["history"], run["history"][1:]):
                first, last = earlier["episode"], later["episode"]
                rows = training[first:last]
                reports = [json.loads((directory / f"probe-{episode}.json").read_text(encoding="utf-8"))
                           for episode in (first, last)]
                changes = [item["probe"] for item in run["regressions"]
                           if item["from"] == first and item["to"] == last]
                flips = {}
                for name in changes:
                    before, after = (report["probes"][name]["decisions"] for report in reports)
                    matches = []
                    for a, b in zip(before, after):
                        if a["local_observations"] != b["local_observations"] or a["masks"] != b["masks"]:
                            break
                        for role in ROLES:
                            if a["actions"][role] != b["actions"][role]:
                                matches.append({
                                    "role": role, "time": a["time"], "mask": a["masks"][role],
                                    "actions": [a["actions"][role], b["actions"][role]],
                                    "utilities": [a["q_values"][role], b["q_values"][role]],
                                })
                        if a["actions"] != b["actions"]:
                            break
                    flips[name] = matches
                windows.append({
                    "arm": arm, "seed": int(seed), "from": first, "to": last, "regressions": changes,
                    "epsilon": [earlier["epsilon"], later["epsilon"]],
                    "target_update_counts": dict(Counter(row["target_update"] or "none" for row in rows)),
                    "mean_td_loss": mean(row["loss"] for row in rows if row["loss"] is not None),
                    "mean_gradient_norm": mean(row["gradient_norm_pre_clip"] for row in rows
                                               if row["gradient_norm_pre_clip"] is not None),
                    "replay_samples": dict(Counter(case for row in rows for case in row["replay_sample"])),
                    "aligned_prefix_action_flips": flips,
                })
    return windows


def run_stability(output: Path, design_path: Path, episodes: int, ablation_episodes: int) -> dict:
    if not 4 <= episodes <= 1200 or not (ablation_episodes == 0 or 4 <= ablation_episodes <= episodes):
        raise ValueError("Use 4–1200 episodes, and zero or a matched-prefix ablation budget")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    design = json.loads(design_path.read_text(encoding="utf-8"))
    suites = {split: tuple(Scenario.from_record(row) for row in rows) for split, rows in design["suites"].items()}
    settings = AdvertisementSettings(**design["observation_ablation"]) if design.get("observation_ablation") else None
    options = {"resource_aware": True, "advertisements": settings}
    primary, ablations = configurations()
    output.mkdir(parents=True, exist_ok=False)
    _write(output / "frozen-design.json", design)
    _write(output / "configuration-audit.json", {
        "sources": {
            "learner": "src/coheal/learning/qmix.py", "network": "src/coheal/learning/qmix_networks.py",
            "replay": "src/coheal/learning/replay.py", "rollout": "src/coheal/learning/qmix_runner.py",
            "diagnostic_defaults": "src/coheal/learning/qmix_diagnostics.py",
        },
        "published_reference": "https://doi.org/10.1016/j.cie.2026.112177",
        "reference_settings_from_request": {
            "optimizer": "Adam", "learning_rate": .0001, "gamma": .99, "target_tau": .05,
            "replay_capacity_entries": 1000000, "batch_size": 64, "epsilon_start": 1,
            "epsilon_end": .05, "epsilon_decay": .996, "dan_embedding": 128, "mlp_hidden": 128,
            "mixing_units": 64, "loss": "mse", "curve_episodes": 1200,
        },
        "current_defaults": asdict(QMIXConfig()), "optimizer": "Adam",
        "adam_other_defaults": {"betas": [.9, .999], "eps": 1e-8, "weight_decay": 0},
        "replay_unit": "whole episode", "replay_sampling": "uniform without replacement; FIFO eviction",
        "effective": {name: asdict(config) for name, config in {**primary, **ablations}.items()},
        "reward": asdict(RewardWeights()), "updates_per_episode_after_warmup": 1,
        "checkpoint_plan": CHECKPOINTS, "episodes": episodes, "ablation_episodes": ablation_episodes,
        "seeds": SEEDS, "ablation_seeds": [SEEDS[0]], "decision_interval_seconds": 1,
        "truncation_bootstraps": True,
    })
    start = perf_counter()
    result = {"primary": {}, "ablations": {}}
    for name, config in primary.items():
        result["primary"][name] = {}
        for seed in SEEDS:
            result["primary"][name][str(seed)] = _run(
                output / name / f"seed-{seed}", config, episodes, seed, suites, options,
                design["evaluation_seed"], held_out=True,
            )
        _write(output / "summary.json", result)
    if ablation_episodes:
        for name, config in ablations.items():
            result["ablations"][name] = _run(
                output / "ablations" / name, config, ablation_episodes, SEEDS[0], suites, options,
                design["evaluation_seed"], held_out=False,
            )
    result["runtime_seconds"] = perf_counter() - start
    _write(output / "summary.json", result)
    _write(output / "regression-windows.json", regression_windows(output, result))
    return result
