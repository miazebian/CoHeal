"""Step 2: learned baselines in the five-UAV recovery environment.

SYNTHETIC MODEL RESULTS on DEVELOPMENT data (a fresh scenario seed; the final
held-out evaluation is a separate, later run with yet another seed).

Arms (identical observations of the same delivered evidence, identical action
catalog, faults, reward, training budget and hyperparameters):
  QMIX            Rashid et al.: recurrent QMIX; only local process facts are
                  masked (authorized, not busy); infeasible commands are
                  rejected by the simulator.
  MATRA_ADAPTED   Wu et al. 2026 adapted: QMIX + simplified Dynamic Agent
                  Network (attention over per-UAV report blocks) + invalid
                  action masking of infrastructure/action constraints. The
                  acting role's OWN prerequisites are not checked (liveness only).
  COHEAL_QMIX     QMIX + CoHeal dependency-aware masks (own prerequisites checked).
  RULE_*          the repo's deterministic rule on each mask mode (no training).

Hyperparameters for every learned arm: MATRA's published settings (Adam 1e-4,
gamma 0.99, soft target tau 0.05, MSE, epsilon 1 -> 0.05 by x0.996 per episode,
128-unit networks, 64-unit mixer), except batch 4 episodes / replay 128 episodes
(CPU budget; stated deviation). The ``operational`` observation field follows
each arm's own health model unless ``strict_operational`` forces CoHeal's
dependency-derived value for every arm.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter

import torch

from coheal.core.dependencies import operationally_available
from coheal.learning.dan_network import DANAgentNetwork
from coheal.learning.environment import ACTIONS, ROLES
from coheal.learning.qmix import QMIX, QMIXConfig
from coheal.learning.qmix_networks import AgentNetwork
from coheal.learning.qmix_runner import central_features, play
from coheal.learning.replay import EpisodeReplay
from coheal.learning.resource_observation import AdvertisementSettings
from coheal.scenarios.learning_demo import LearningVariant
from coheal.scenarios.qmix_scenarios import Scenario
from coheal.simulation.timeline import Durations

LEARNED = {"QMIX": ("none", "gru"), "MATRA_ADAPTED": ("liveness", "dan"),
           "COHEAL_QMIX": ("dependency", "gru")}
RULES = {"RULE_NONE": "none", "RULE_LIVENESS": "liveness", "RULE_DEPENDENCY": "dependency"}
COMPARISONS = (("COHEAL_QMIX", "QMIX"), ("COHEAL_QMIX", "MATRA_ADAPTED"),
               ("MATRA_ADAPTED", "QMIX"), ("COHEAL_QMIX", "RULE_DEPENDENCY"),
               ("RULE_DEPENDENCY", "RULE_LIVENESS"))
METRICS = {"mission_loss": False, "recovery_success": True,
           "horizon_capped_recovery_seconds": False, "rejections": False,
           "communication_bytes": False, "energy": False}
MATRA_CONFIG = QMIXConfig(learning_rate=1e-4, gamma=.99, batch_size=4, replay_size=128,
                          agent_hidden=128, mixer_hidden=64, hyper_hidden=32, target_tau=.05,
                          loss="mse", epsilon_start=1, epsilon_end=.05, epsilon_decay=.996)
ADVERTISEMENTS = AdvertisementSettings(delay=1, expires=3, size=12, drop_every=0)
CODE_FILES = ("scenarios/learned_baselines.py", "learning/environment.py", "learning/dan_network.py",
              "learning/qmix.py", "learning/qmix_networks.py", "learning/qmix_runner.py",
              "scenarios/qmix_scenarios.py", "scenarios/learning_demo.py", "learning/observation.py")


@dataclass(frozen=True)
class BaselineSpec:
    scenario_seed: int = 20261128
    train_cases: int = 24
    validation_cases: int = 12
    evaluation_cases: int = 24
    episodes: int = 1200
    seeds: tuple[int, ...] = (7, 19, 31, 43, 59)
    validation_interval: int = 100
    evaluation_seed: int = 101
    strict_operational: bool = False
    bootstrap_replicates: int = 10000
    # (A) framework comparison: only arms that include CoHeal's recovery plane get Seeds.
    framework: bool = False
    # (B) failure families hidden from training AND validation (unseen at evaluation).
    train_exclude: tuple[str, ...] = ()
    # (C) seconds an unanswered command from a non-operational agent holds its locks.
    stale_claim_timeout: float = 0.0
    # Fault already present at the first decision (no pre-fault window in which a
    # proactive route could pre-empt the gray failure): every arm must REACT.
    fault_at_start: bool = False

    def __post_init__(self):
        if (min(self.train_cases, self.validation_cases, self.evaluation_cases) < 6
                or self.episodes < self.validation_interval or not self.seeds
                or self.validation_interval < 1 or self.stale_claim_timeout < 0
                or not set(self.train_exclude) < set(FAMILY_CYCLE)):
            raise ValueError("Invalid learned-baseline specification")


FAMILY_CYCLE = ("gray_cooperation", "gray_cooperation", "agent_working",
                "seed_coordination", "gray_cooperation", "structural_block")
BLOCK_REASONS = {"energy": "The sole catalog relay provider has no energy and budgets cannot replenish.",
                 "provider": "The sole catalog relay provider is destroyed.",
                 "storage": "Required mission storage is down and no action repairs it."}


def baseline_split(split: str, count: int, seed: int,
                   exclude: tuple[str, ...] = (), fault_at_start: bool = False) -> tuple[Scenario, ...]:
    """Fixed-proportion families for this experiment (the original generator has
    almost no recoverable gray cases). Each split uses its own random stream and
    fractional failure-time offset, so the three families never coincide.

      gray_cooperation   R1 is assigned, its host stays alive, but it loses its
                         D5 dependency; R2 must activate the D2->D5 route
                         (co-recovery) before R1 can relay.
      agent_working      R2 is assigned and fully operational (Track 1).
      seed_coordination  R1's process is lost; a scheduled Seed rebuilds it.
      structural_block   no action sequence can restore the mission.
    """
    group = ("train", "validation", "development_eval").index(split)
    rng = Random(seed + 7919 * group)
    cases = []
    index = -1
    while len(cases) < count:
        index += 1
        family = FAMILY_CYCLE[index % len(FAMILY_CYCLE)]
        durations = Durations(bootstrap=rng.choice((2., 2.5, 3.)), route_activation=rng.choice((.5, 1., 1.5)),
                              relay_reassignment=rng.choice((1., 1.5, 2.)),
                              task_reassignment=rng.choice((.5, 1.)), service_configuration=rng.choice((.5, 1.)))
        failure_time = (0, .25, .5)[group] + rng.randrange(2)
        base = dict(relay_energy=rng.randint(2, 4), failure_time=0 if fault_at_start else failure_time,
                    durations=durations, horizon=14)
        reconstruct, reason = False, None
        if family == "gray_cooperation":
            variant = LearningVariant(route_active=False, extra_dependency=True, assignments=("R1",), **base)
        elif family == "agent_working":
            variant = LearningVariant(route_active=True, extra_dependency=rng.random() < .5,
                                      assignments=("R2",), **base)
        elif family == "seed_coordination":
            reconstruct = True
            variant = LearningVariant(route_active=rng.random() < .5, extra_dependency=False,
                                      assignments=rng.choice((("R1",), ("R1", "R2"))), **base)
        else:
            block = rng.choice(tuple(BLOCK_REASONS))
            reason = BLOCK_REASONS[block]
            variant = LearningVariant(route_active=True, extra_dependency=rng.random() < .5, assignments=("R1",),
                                      permanent_block=block, **{**base, "relay_energy": 0 if block == "energy"
                                                                 else base["relay_energy"]})
        if family not in exclude:  # random draws above are made either way: streams stay aligned
            cases.append(Scenario(f"{split}-{index:03d}-{family}", reconstruct, variant, reason))
    return tuple(cases)


def suites(spec: BaselineSpec) -> dict[str, tuple[Scenario, ...]]:
    return {"train": baseline_split("train", spec.train_cases, spec.scenario_seed, spec.train_exclude,
                                    spec.fault_at_start),
            "validation": baseline_split("validation", spec.validation_cases, spec.scenario_seed,
                                         spec.train_exclude, spec.fault_at_start),
            "development_eval": baseline_split("development_eval", spec.evaluation_cases, spec.scenario_seed,
                                               (), spec.fault_at_start)}


WITH_RECOVERY_PLANE = frozenset({"COHEAL_QMIX", "RULE_DEPENDENCY"})


def options(mode: str, spec: BaselineSpec, arm: str | None = None) -> dict:
    seeds = not spec.framework or arm is None or arm in WITH_RECOVERY_PLANE
    return {"resource_aware": True, "advertisements": ADVERTISEMENTS, "mask_mode": mode,
            "operational_feature": "dependency" if spec.strict_operational else None,
            "seed_enabled": seeds, "stale_claim_timeout": spec.stale_claim_timeout}


def case_tags(case: Scenario) -> dict:
    """Simulator-truth tags (for grouping only; never shown to any arm)."""
    env = case.environment(resource_aware=True, advertisements=ADVERTISEMENTS)
    env.reset()
    while env.get_global_state(include_history=False)["time"] <= case.variant.failure_time:
        env.step({role: 0 for role in ROLES})
    state = env.get_global_state(include_history=False)["snapshot"]
    task = next(iter(state.services.values())).task
    gray = any(state.network.is_operational(state.instances[role].role.host)
               and state.instances[role].role.enabled
               and not operationally_available(state.instances[role].role, state.network)
               for role in task.responsible_role_ids)
    return {"case": case.name, "family": case.name.split("-", 2)[-1], "difficulty": case.difficulty,
            "failure_category": case.failure_category,
            "recoverable": case.impossible_reason is None, "assigned_role_gray_failed": gray}


def _network(kind: str, env, config: QMIXConfig):
    if kind == "dan":
        return DANAgentNetwork(tuple(env.observation_fields), len(ACTIONS), len(ROLES),
                               config.agent_hidden, config.previous_action)
    return AgentNetwork(len(env.observation_fields), len(ACTIONS), len(ROLES),
                        config.agent_hidden, config.previous_action)


def _greedy(network, cases, opts, seed) -> dict:
    return {case.name: play(case.environment(**opts), "qmix", seed, network=network)[1] for case in cases}


def train_arm(arm: str, seed: int, spec: BaselineSpec, splits: dict, directory: Path, progress=None) -> dict:
    mode, kind = LEARNED[arm]
    opts = options(mode, spec, arm)
    config = MATRA_CONFIG
    torch.manual_seed(seed)
    reference = splits["train"][0].environment(**opts)
    state_fields = tuple(central_features(reference, reference.get_global_state()))
    agent = _network(kind, reference, config)
    learner = QMIX(len(reference.observation_fields), len(state_fields), len(ACTIONS), len(ROLES),
                   config, agent=agent)
    replay = EpisodeReplay(config.replay_size, seed)
    best, history, steps = None, [], 0
    start = perf_counter()
    for episode in range(1, spec.episodes + 1):
        case = splits["train"][(episode - 1) % len(splits["train"])]
        record, _ = play(case.environment(**opts), "qmix", seed + 2 * (episode - 1),
                         network=learner.agent, epsilon=config.epsilon(episode - 1), record=True)
        steps += len(record.transitions)
        replay.append(replace(record, label=case.name))
        if len(replay) >= config.batch_size:
            learner.train_batch(replay.sample(config.batch_size))
        if episode % spec.validation_interval and episode != spec.episodes:
            continue
        validation = _greedy(learner.agent, splits["validation"], opts, spec.evaluation_seed)
        recoverable = [validation[case.name] for case in splits["validation"] if not case.impossible_reason]
        row = {"episode": episode, "validation_successes": sum(item["recovery_success"] for item in recoverable),
               "validation_loss": mean(item["mission_loss"] for item in recoverable)}
        history.append(row)
        key = (-row["validation_successes"], row["validation_loss"], episode)
        if best is None or key < best[0]:
            best = (key, episode, deepcopy(learner.agent.state_dict()))
        if progress is not None:
            progress(f"  {arm} seed {seed} episode {episode}: validation {row['validation_successes']}/"
                     f"{len(recoverable)} recovered, loss {row['validation_loss']:.3f}")
    training_seconds = perf_counter() - start
    selected = _network(kind, reference, config)
    selected.load_state_dict(best[2])
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"arm": arm, "seed": seed, "episode": best[1], "agent": best[2],
                "network": kind, "mask_mode": mode}, directory / f"{arm}-seed{seed}.pt")
    evaluation = _greedy(selected, splits["development_eval"], opts, spec.evaluation_seed)
    return {"arm": arm, "seed": seed, "selected_episode": best[1], "environment_steps": steps,
            "optimizer_updates": learner.updates, "training_seconds": training_seconds,
            "parameters": sum(item.numel() for item in selected.parameters()),
            "history": history, "evaluation": evaluation}


def _bootstrap(values: list[float], replicates: int, seed: int) -> list[float] | None:
    if not values:
        return None
    rng = Random(seed)
    estimates = sorted(mean(rng.choice(values) for _ in values) for _ in range(replicates))
    return [estimates[int(.025 * replicates)], estimates[int(.975 * replicates) - 1]]


def _value(metrics: dict, metric: str) -> float:
    value = metrics[metric]
    return float(value) if value is not None else 0.0


def summarize(rows: list[dict], tags: dict, spec: BaselineSpec,
              comparisons: tuple = COMPARISONS, learned: tuple = tuple(LEARNED)) -> dict:
    """Case is the paired unit; each learned arm is first averaged over its seeds."""
    arms = sorted({row["arm"] for row in rows})
    per_case = {arm: {} for arm in arms}
    for row in rows:
        per_case[row["arm"]].setdefault(row["case"], []).append(row["metrics"])
    groups = {"all": lambda tag: True, "recoverable": lambda tag: tag["recoverable"],
              "gray_assigned_role": lambda tag: tag["recoverable"] and tag["assigned_role_gray_failed"],
              "not_gray": lambda tag: tag["recoverable"] and not tag["assigned_role_gray_failed"],
              "structural_block": lambda tag: not tag["recoverable"]}
    for family in sorted({tag["family"] for tag in tags.values()}):
        groups[f"family={family}"] = lambda tag, f=family: tag["family"] == f
    output = {"groups": {}, "per_seed": {}}
    for group, keep in groups.items():
        cases = [case for case, tag in tags.items() if keep(tag)]
        if not cases:
            continue
        table = {}
        for arm in arms:
            table[arm] = {metric: {"mean": mean(mean(_value(m, metric) for m in per_case[arm][case]) for case in cases),
                                   "ci95": _bootstrap([mean(_value(m, metric) for m in per_case[arm][case])
                                                       for case in cases], spec.bootstrap_replicates, 11)}
                          for metric in METRICS}
        contrasts = {}
        for lhs, rhs in comparisons:
            if lhs not in per_case or rhs not in per_case:
                continue
            for metric, larger_better in METRICS.items():
                diffs = [mean(_value(m, metric) for m in per_case[lhs][case])
                         - mean(_value(m, metric) for m in per_case[rhs][case]) for case in cases]
                better = sum(d > 1e-9 if larger_better else d < -1e-9 for d in diffs)
                worse = sum(d < -1e-9 if larger_better else d > 1e-9 for d in diffs)
                contrasts[f"{lhs}-minus-{rhs}|{metric}"] = {
                    "mean_difference": mean(diffs), "ci95": _bootstrap(diffs, spec.bootstrap_replicates, 17),
                    "case_wins_ties_losses": [better, len(diffs) - better - worse, worse],
                    "n_cases": len(diffs)}
        output["groups"][group] = {"n_cases": len(cases), "arms": table, "contrasts": contrasts}
    for arm in learned:
        seeds = sorted({row["seed"] for row in rows if row["arm"] == arm})
        output["per_seed"][arm] = {str(seed): {
            "mission_loss": mean(row["metrics"]["mission_loss"] for row in rows
                                 if row["arm"] == arm and row["seed"] == seed),
            "recovered": sum(row["metrics"]["recovery_success"] for row in rows
                             if row["arm"] == arm and row["seed"] == seed)} for seed in seeds}
    return output


def run_learned_baselines(spec: BaselineSpec, output: Path, progress=None) -> dict:
    splits = suites(spec)
    tags = {case.name: case_tags(case) for case in splits["development_eval"]}
    rows, runs = [], []
    for arm, mode in RULES.items():
        for case in splits["development_eval"]:
            metrics = play(case.environment(**options(mode, spec, arm)), "rule", spec.evaluation_seed)[1]
            rows.append({"arm": arm, "seed": None, "case": case.name, "metrics": metrics})
    for arm in LEARNED:
        for seed in spec.seeds:
            if progress is not None:
                progress(f"training {arm} seed {seed} ({spec.episodes} episodes)")
            run = train_arm(arm, seed, spec, splits, output / "checkpoints", progress)
            runs.append({key: value for key, value in run.items() if key != "evaluation"})
            rows += [{"arm": arm, "seed": seed, "case": case, "metrics": metrics}
                     for case, metrics in run["evaluation"].items()]
    root = Path(__file__).resolve().parents[1]
    manifest = {name: [asdict(case) | {"variant": {**asdict(case.variant),
                                                   "durations": asdict(case.variant.durations)}}
                       for case in cases] for name, cases in splits.items()}
    canonical = json.dumps({"spec": asdict(spec), "manifest": manifest}, sort_keys=True, default=str)
    return {"label": "Step 2: learned baselines (SYNTHETIC; development data)",
            "spec": asdict(spec), "config": asdict(MATRA_CONFIG), "advertisements": asdict(ADVERTISEMENTS),
            "manifest": manifest, "tags": tags,
            "freeze": {"manifest_sha256": sha256(canonical.encode()).hexdigest(),
                       "code_sha256": {name: sha256((root / name).read_bytes()).hexdigest()
                                       for name in CODE_FILES}},
            "runs": runs, "rows": rows, "summary": summarize(rows, tags, spec),
            "assumptions": {
                "matched": "same delivered evidence, observation layout, action catalog, faults, reward, episodes, updates and hyperparameters for every learned arm",
                "differences": "QMIX: no feasibility mask; MATRA_ADAPTED: attention encoder + liveness/infrastructure mask; COHEAL_QMIX: dependency-aware mask",
                "operational_field": "follows each arm's health model (liveness for QMIX/MATRA, dependency for CoHeal) unless strict_operational",
                "matra_deviations": "entities are per-UAV report blocks; GRU kept; batch 4 / replay 128 episodes instead of 64 / 1e6 entries",
                "unit": "evaluation case; learned arms averaged over training seeds first; bootstrap over cases",
                "data": "development split from a fresh scenario seed; NOT the final held-out evaluation",
                "framework_A": ("ON: only COHEAL_QMIX and RULE_DEPENDENCY have Recovery Seeds (MATRA/QMIX as published have none)"
                                if spec.framework else "off: every arm gets the scheduled Seed reconstruction"),
                "unseen_B": (f"families hidden from training and validation: {list(spec.train_exclude)}"
                             if spec.train_exclude else "off: all families seen in training"),
                "fault_timing": ("fault present at the first decision (reactive regime)" if spec.fault_at_start
                                 else "fault 0-1.5 s into the episode (a pre-fault proactive route can pre-empt gray failures)"),
                "costly_detection_C": (f"unanswered commands from non-operational agents hold locks for {spec.stale_claim_timeout} s"
                                       if spec.stale_claim_timeout else "off: infeasible commands are rejected instantly")}}


def _fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


def render_report(report: dict) -> str:
    summary, spec = report["summary"], report["spec"]
    lines = [f"# {report['label']}", "",
             f"{spec['episodes']} training episodes × {len(spec['seeds'])} seeds per learned arm; "
             f"{spec['evaluation_cases']} development evaluation cases. "
             f"strict_operational={spec['strict_operational']}, framework(A)={spec['framework']}, "
             f"train_exclude(B)={list(spec['train_exclude'])}, stale_claim_timeout(C)={spec['stale_claim_timeout']} s, "
             f"fault_at_start={spec['fault_at_start']}. Manifest `{report['freeze']['manifest_sha256'][:16]}…`.", "",
             "Negative Δ = left arm better for loss, delay, rejections, bytes, energy; positive Δ = better for recovery_success.", ""]
    for group, data in summary["groups"].items():
        lines += [f"## {group} ({data['n_cases']} cases)", "",
                  "| arm | mission loss [95% CI] | recovered fraction | capped delay (s) | rejections |",
                  "|---|---|---|---|---|"]
        for arm, metrics in data["arms"].items():
            loss = metrics["mission_loss"]
            ci = loss["ci95"]
            lines.append(f"| {arm} | {_fmt(loss['mean'])} [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
                         f"{_fmt(metrics['recovery_success']['mean'], 2)} | "
                         f"{_fmt(metrics['horizon_capped_recovery_seconds']['mean'], 2)} | "
                         f"{_fmt(metrics['rejections']['mean'], 2)} |")
        lines += ["", "| contrast | metric | mean Δ | 95% CI | case W/T/L |", "|---|---|---|---|---|"]
        for key, value in data["contrasts"].items():
            if key.split("|")[1] not in ("mission_loss", "recovery_success"):
                continue
            ci = value["ci95"]
            lines.append(f"| {key.split('|')[0]} | {key.split('|')[1]} | {_fmt(value['mean_difference'])} | "
                         f"[{_fmt(ci[0])}, {_fmt(ci[1])}] | {'/'.join(map(str, value['case_wins_ties_losses']))} |")
        lines.append("")
    lines += ["## Per training seed (development evaluation)", "", "| arm | seed | mean loss | recovered |", "|---|---|---|---|"]
    for arm, seeds in summary["per_seed"].items():
        for seed, value in seeds.items():
            lines.append(f"| {arm} | {seed} | {value['mission_loss']:.3f} | {value['recovered']} |")
    lines += ["", "## Training cost", "", "| arm | seed | selected episode | env steps | updates | seconds | parameters |",
              "|---|---|---|---|---|---|---|"]
    for run in report["runs"]:
        lines.append(f"| {run['arm']} | {run['seed']} | {run['selected_episode']} | {run['environment_steps']} | "
                     f"{run['optimizer_updates']} | {run['training_seconds']:.0f} | {run['parameters']} |")
    lines += ["", "## Assumptions", ""] + [f"- **{k}**: {v}" for k, v in report["assumptions"].items()]
    return "\n".join(lines) + "\n"


def save_learned_baselines(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("spec", "config", "manifest", "tags", "freeze", "runs"):
        (output / f"{name}.json").write_text(json.dumps(report[name], indent=2, default=str), encoding="utf-8")
    (output / "rows.jsonl").write_text("\n".join(json.dumps(row, default=str) for row in report["rows"]) + "\n",
                                       encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"label": report["label"], **report["summary"],
                                                     "assumptions": report["assumptions"]}, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")
