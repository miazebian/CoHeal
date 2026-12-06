"""Step 3: GDRR-inspired centralized baseline, evaluated on the SAME cases as a
finished Step 2 run (SYNTHETIC; development data).

The reference run (artifacts/learned-*) fixes the spec, the case manifest, the
training seeds and the other arms' results. This module re-derives the splits
from the reference spec, refuses to continue unless the manifest hash matches
the reference freeze, trains GDRR for each controller placement with the same
episode budget, validation interval, checkpoint rule and evaluation seed, and
merges its rows with the reference rows into one paired report.
"""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

from coheal.learning.environment import ROLES
from coheal.learning.gdrr_policy import (GDRR_CONFIG, PLACEMENTS, PPO, CentralController,
                                         HierarchicalPolicy, advantages)
from coheal.learning.qmix_runner import play
from coheal.scenarios.learned_baselines import (COMPARISONS, BaselineSpec, options, render_report,
                                                suites, summarize)

GDRR_ARMS = {"GDRR_IMMORTAL": "immortal", "GDRR_ON_R1": "R1"}
GDRR_MASK = "liveness"
GDRR_COMPARISONS = COMPARISONS + (("COHEAL_QMIX", "GDRR_IMMORTAL"), ("COHEAL_QMIX", "GDRR_ON_R1"),
                                  ("GDRR_ON_R1", "GDRR_IMMORTAL"), ("RULE_DEPENDENCY", "GDRR_ON_R1"))
CODE_FILES = ("scenarios/gdrr_baseline.py", "learning/gdrr_policy.py", "learning/qmix_runner.py",
              "scenarios/learned_baselines.py", "learning/environment.py")


def load_reference(reference: Path) -> tuple[BaselineSpec, dict, list[dict], list[dict], dict]:
    raw = json.loads((reference / "spec.json").read_text(encoding="utf-8"))
    spec = BaselineSpec(**{key: tuple(value) if isinstance(value, list) else value for key, value in raw.items()})
    freeze = json.loads((reference / "freeze.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (reference / "rows.jsonl").read_text(encoding="utf-8").splitlines() if line]
    runs = json.loads((reference / "runs.json").read_text(encoding="utf-8"))
    tags = json.loads((reference / "tags.json").read_text(encoding="utf-8"))
    return spec, freeze, rows, runs, tags


def manifest_hash(spec: BaselineSpec, splits: dict) -> str:
    """Identical canonical form to learned_baselines.run_learned_baselines."""
    manifest = {name: [asdict(case) | {"variant": {**asdict(case.variant),
                                                   "durations": asdict(case.variant.durations)}}
                       for case in cases] for name, cases in splits.items()}
    canonical = json.dumps({"spec": asdict(spec), "manifest": manifest}, sort_keys=True, default=str)
    return sha256(canonical.encode()).hexdigest()


def _episode(env, controller: CentralController, config=GDRR_CONFIG) -> list[dict]:
    """One sampled training episode; each step's reward goes to the decision that
    preceded it (steps with the controller down add to the last decision)."""
    observations, masks, done = env.reset(), env.get_available_actions(), False
    controller.reset()
    rewards: list[float] = []
    while not done:
        before = len(controller.decisions)
        joint = controller(observations, masks, env)
        observations, reward, done, masks = env.step(joint)
        if len(controller.decisions) > before:
            rewards.append(reward)
        elif rewards:
            rewards[-1] += reward
    decisions = controller.decisions
    advantage, returns = advantages(rewards, [d["value"] for d in decisions], config)
    for decision, a, r in zip(decisions, advantage, returns):
        decision["advantage"], decision["return"] = a, r
    return decisions


def _greedy(network, placement, cases, opts, seed) -> dict:
    return {case.name: play(case.environment(**opts), "central", seed,
                            central=CentralController(network, placement))[1] for case in cases}


def train_gdrr(arm: str, seed: int, spec: BaselineSpec, splits: dict, directory: Path, progress=None) -> dict:
    placement = GDRR_ARMS[arm]
    opts = options(GDRR_MASK, spec, arm)
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    reference = splits["train"][0].environment(**opts)
    network = HierarchicalPolicy(len(reference.observation_fields))
    learner = PPO(network)
    sampler = CentralController(network, placement, sample=True, generator=generator)
    best, history, steps, batch = None, [], 0, []
    start = perf_counter()
    for episode in range(1, spec.episodes + 1):
        case = splits["train"][(episode - 1) % len(splits["train"])]
        batch += _episode(case.environment(**opts), sampler)
        steps += case.variant.horizon
        if len(batch) >= GDRR_CONFIG.batch_decisions:
            learner.update(batch)
            batch = []
        if episode % spec.validation_interval and episode != spec.episodes:
            continue
        validation = _greedy(network, placement, splits["validation"], opts, spec.evaluation_seed)
        recoverable = [validation[case.name] for case in splits["validation"] if not case.impossible_reason]
        row = {"episode": episode, "validation_successes": sum(item["recovery_success"] for item in recoverable),
               "validation_loss": mean(item["mission_loss"] for item in recoverable)}
        history.append(row)
        key = (-row["validation_successes"], row["validation_loss"], episode)   # same rule as Step 2
        if best is None or key < best[0]:
            best = (key, episode, deepcopy(network.state_dict()))
        if progress is not None:
            progress(f"  {arm} seed {seed} episode {episode}: validation {row['validation_successes']}/"
                     f"{len(recoverable)} recovered, loss {row['validation_loss']:.3f}")
    training_seconds = perf_counter() - start
    selected = HierarchicalPolicy(len(reference.observation_fields))
    selected.load_state_dict(best[2])
    directory.mkdir(parents=True, exist_ok=True)
    torch.save({"arm": arm, "seed": seed, "episode": best[1], "policy": best[2], "placement": placement,
                "mask_mode": GDRR_MASK, "config": asdict(GDRR_CONFIG)}, directory / f"{arm}-seed{seed}.pt")
    evaluation = _greedy(selected, placement, splits["development_eval"], opts, spec.evaluation_seed)
    return {"arm": arm, "seed": seed, "selected_episode": best[1], "environment_steps": steps,
            "optimizer_updates": learner.updates, "training_seconds": training_seconds,
            "parameters": sum(item.numel() for item in selected.parameters()),
            "history": history, "evaluation": evaluation}


def run_gdrr_baseline(reference: Path, output: Path, progress=None, *, episodes: int | None = None) -> dict:
    spec, freeze, reference_rows, reference_runs, tags = load_reference(reference)
    if episodes is not None:   # tests only: a shorter budget breaks the matched-budget comparison
        spec = BaselineSpec(**{**asdict(spec), "episodes": episodes})
    splits = suites(spec)
    check = manifest_hash(BaselineSpec(**{**asdict(spec), "episodes": json.loads(
        (reference / "spec.json").read_text(encoding="utf-8"))["episodes"]}), splits)
    if check != freeze["manifest_sha256"]:
        raise ValueError("Reference manifest hash does not match: the cases would not be paired")
    rows, runs = [], []
    for arm in GDRR_ARMS:
        for seed in spec.seeds:
            if progress is not None:
                progress(f"training {arm} seed {seed} ({spec.episodes} episodes)")
            run = train_gdrr(arm, seed, spec, splits, output / "checkpoints", progress)
            runs.append({key: value for key, value in run.items() if key != "evaluation"})
            rows += [{"arm": arm, "seed": seed, "case": case, "metrics": metrics}
                     for case, metrics in run["evaluation"].items()]
    merged = reference_rows + rows
    learned = ("QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", *GDRR_ARMS)
    root = Path(__file__).resolve().parents[1]
    return {"label": f"Step 3: GDRR-inspired baseline (SYNTHETIC; development data; reference {reference.name})",
            "reference": str(reference), "spec": asdict(spec), "config": asdict(GDRR_CONFIG),
            "tags": tags, "freeze": {"manifest_sha256": check, "reference_freeze": freeze,
                                     "code_sha256": {name: sha256((root / name).read_bytes()).hexdigest()
                                                     for name in CODE_FILES}},
            "runs": reference_runs + runs, "rows": rows,
            "summary": summarize(merged, tags, spec, GDRR_COMPARISONS, learned),
            "assumptions": {
                "matched": "same cases (manifest hash checked), faults, reward, episode budget, validation rule, "
                           "checkpoint rule and evaluation seed as the reference run",
                "gdrr_kept": "one central controller; two-level policy (upper: which agent / wait, lower: route, relay "
                             "or reassign); PPO with GDRR settings (Adam 3e-4, gamma 0.99, clip 0.2, batch 128 decisions, "
                             "128/64 units; GAE 0.95, 4 epochs, entropy 0.01 are our choices)",
                "gdrr_simplified": "MLP instead of multi-scale graph diffusion; chain-importance pruning omitted (one task); "
                                   "one command per decision; liveness/infrastructure masks (own prerequisites unchecked)",
                "information": "the controller sees BOTH agents' delivered observations (more than any decentralized arm)",
                "placements": "GDRR_IMMORTAL: never fails, reaches every agent (the paper's assumption). GDRR_ON_R1: runs "
                              "inside the R1 recovery process; down while that process/host is down; commands only "
                              "reachable agents; restored when a Seed rebuilds R1 (Seeds follow the reference framework flag)",
                "communication": "command/report bytes between controller and executors are NOT added (favours GDRR)",
                "unit": "evaluation case; learned arms averaged over training seeds first; bootstrap over cases",
                "data": "development split; NOT the final held-out evaluation"}}


def save_gdrr_baseline(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("spec", "config", "freeze", "runs"):
        (output / f"{name}.json").write_text(json.dumps(report[name], indent=2, default=str), encoding="utf-8")
    (output / "rows.jsonl").write_text("\n".join(json.dumps(row, default=str) for row in report["rows"]) + "\n",
                                       encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"label": report["label"], **report["summary"],
                                                     "assumptions": report["assumptions"]}, indent=2), encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")
