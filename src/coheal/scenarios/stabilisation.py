"""Step 3b: stabilised training of every learned arm (Part B) and the 5-UAV
scenario-variant suite for Result 1 (Part C1). SYNTHETIC; DEVELOPMENT data only.

Plan: artifacts/step3b-stabilisation/PLAN.md (v2). Everything here follows it:
  * one resumable unit = (suite, setting, arm, config, seed): its own JSON result,
    checkpoint and log; existing results are reused, never overwritten;
  * checkpoint selection = lowest WORST-FAMILY validation loss, then overall
    validation loss, then earliest episode (identical for every arm);
  * Stage-1 config score = mean over seeds of the mean worst-family validation
    loss over the LAST 5 checkpoints (development-eval results are never used);
  * collapse = < half of the recoverable cases recovered in any family that
    RULE_DEPENDENCY recovers fully (validation: Stage-1 stop rule; development:
    reported). In setting B the unseen gray family is excluded from collapse and
    reported separately.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import perf_counter

import torch

from coheal.learning.environment import ACTIONS, ROLES
from coheal.learning.gdrr_policy import (GDRR_CONFIG, PPO, CentralController, HierarchicalPolicy,
                                         advantages, controller_status)
from coheal.learning.policies import resource_rule
from coheal.learning.qmix import QMIX
from coheal.learning.qmix_runner import central_features, play
from coheal.learning.replay import EpisodeReplay
from coheal.scenarios.gdrr_baseline import _episode
from coheal.scenarios.learned_baselines import (FAMILY_CYCLE, LEARNED, MATRA_CONFIG, RULES, BaselineSpec,
                                                _network, baseline_split, case_tags, options)
from coheal.scenarios.learning_demo import C1Variant, DVariant, LearningVariant
from coheal.scenarios.qmix_scenarios import Scenario
from coheal.simulation.timeline import Durations

# ---------------------------------------------------------------- configurations
QMIX_CONFIGS = {"Q0": MATRA_CONFIG}
QMIX_CONFIGS["Q1"] = replace(QMIX_CONFIGS["Q0"], batch_size=16, replay_size=512)
QMIX_CONFIGS["Q2"] = replace(QMIX_CONFIGS["Q1"], learning_rate=5e-5, target_tau=.01)
QMIX_CONFIGS["Q3"] = replace(QMIX_CONFIGS["Q2"], loss="huber")
PPO_CONFIGS = {"P0": GDRR_CONFIG}
PPO_CONFIGS["P1"] = replace(PPO_CONFIGS["P0"], learning_rate=1e-4, batch_decisions=512)
PPO_CONFIGS["P2"] = replace(PPO_CONFIGS["P1"], lr_decay=True, entropy_final=.001, target_kl=.02)
PPO_CONFIGS["P3"] = replace(PPO_CONFIGS["P2"], minibatches=4, value_clip=.2)

GDRR = {"GDRR_IMMORTAL": "immortal", "GDRR_ON_R1": "R1", "GDRR_REPLICATED": "replicated",
        "GDRR_PROTECTED_TL": "protected"}
GDRR_MASK = "liveness"
STAGE1_ARMS = ("QMIX", "MATRA_ADAPTED", "COHEAL_QMIX", "GDRR_IMMORTAL", "GDRR_ON_R1")
# New C1 placements have no Stage-1 run: they use GDRR_ON_R1's chosen configuration.
CONFIG_SOURCE = {"GDRR_REPLICATED": "GDRR_ON_R1", "GDRR_PROTECTED_TL": "GDRR_ON_R1"}
# Ablations of COHEAL_QMIX (PLAN.md, "Deviation 4"). Each keeps COHEAL_QMIX's GRU network, its chosen
# Stage-1 config (inherited, never re-tuned), observation fields, hardware and faults, and changes only:
#   (action mask, how `operational` is built, Seed on/off)
ABLATIONS = {"COHEAL_NO_DEP_MASK": ("liveness", "dependency", True),     # mask ignores own prerequisites
             "COHEAL_NO_DEP_OBS": ("dependency", "liveness", True),      # `operational` from liveness
             "COHEAL_NO_DEP": ("liveness", "liveness", True),            # both (2x2 corner; GRU MATRA-like)
             "COHEAL_NO_SEED": ("dependency", "dependency", False)}      # no Recovery Seed
ABLATION_SOURCE = "COHEAL_QMIX"
STAGE1_SEEDS = (7, 19, 31, 43, 59)
FRESH_SEEDS = (71, 83, 97)
SETTINGS = {"R": {}, "A": {"framework": True}, "B": {"train_exclude": ("gray_cooperation",)},
            "C2": {"stale_claim_timeout": 2.0}}
SUITE_SEEDS = {"base": 20261128, "c1": 20261129, "d": 20261202}
# Step 4 held-out suites (FREEZE.md): the same generator as the parent suite, a fresh scenario seed fixed in
# FREEZE.md before any held-out case was generated, and 96 evaluation cases. Only frozen checkpoints are
# evaluated on them (no training, no checkpoint selection); their train/validation splits are unused.
HELDOUT = {"base_h": ("base", 20261211), "c1_h": ("c1", 20261212), "d_h": ("d", 20261213)}
HELDOUT_EVAL_CASES = 96
LAST_K = 5
CODE_FILES = ("scenarios/stabilisation.py", "learning/gdrr_policy.py", "learning/qmix.py",
              "learning/qmix_networks.py", "learning/dan_network.py", "learning/qmix_runner.py",
              "learning/environment.py", "scenarios/learned_baselines.py", "scenarios/learning_demo.py",
              "scenarios/qmix_scenarios.py")


def configs_for(arm: str) -> dict:
    return PPO_CONFIGS if arm in GDRR else QMIX_CONFIGS


def chosen_config(choice: dict, arm: str) -> str | None:
    """The Stage-1 choice for ``arm``; ablations inherit COHEAL_QMIX's (never selected on their own)."""
    if arm in ABLATIONS:
        return choice["arms"][ABLATION_SOURCE]["chosen"]
    return choice["arms"][arm]["chosen"]


def learned_setup(arm: str, spec: BaselineSpec) -> tuple[dict, str, str]:
    """(environment options, network kind, mask mode) for a non-GDRR learned arm."""
    if arm in ABLATIONS:
        mask, operational, seeds = ABLATIONS[arm]
        opts = options(mask, spec, ABLATION_SOURCE) | {"operational_feature": operational}
        if not seeds:
            opts["seed_enabled"] = False
        return opts, "gru", mask
    mode, kind = LEARNED[arm]
    return options(mode, spec, arm), kind, mode


# ---------------------------------------------------------------- suites
def make_spec(suite: str, setting: str, episodes: int = 1200) -> BaselineSpec:
    """``episodes`` other than 1200 is for tests only (breaks the matched budget)."""
    if (suite not in SUITE_SEEDS and suite not in HELDOUT) or setting not in SETTINGS:
        raise ValueError("Unknown suite or setting")
    sizes = {"base": (24, 48, 24), "c1": (48, 48, 48), "d": (48, 48, 48)}[parent_suite(suite)]
    seed = SUITE_SEEDS.get(suite)
    if suite in HELDOUT:
        sizes, seed = (*sizes[:2], HELDOUT_EVAL_CASES), HELDOUT[suite][1]
    return BaselineSpec(scenario_seed=seed, train_cases=sizes[0], validation_cases=sizes[1],
                        evaluation_cases=sizes[2], episodes=episodes, seeds=STAGE1_SEEDS,
                        validation_interval=min(50, max(1, episodes // 2)),
                        fault_at_start=True, **SETTINGS[setting])


C1_CYCLE = ("r1_lost", "gray_cooperation", "r1_lost", "r2_lost", "gray_cooperation", "r1_lost",
            "agent_working", "r1_lost", "gray_cooperation", "r2_lost", "r1_lost", "structural_block",
            "r1_lost", "gray_cooperation", "r1_lost", "r2_lost", "gray_cooperation", "r1_lost",
            "agent_working", "r2_lost", "gray_cooperation", "agent_working", "structural_block", "structural_block")
C1_FAMILIES = ("r1_lost", "r2_lost", "gray_cooperation", "agent_working", "structural_block")
BLOCK_REASONS = {"energy": "The sole catalog relay provider has no energy and budgets cannot replenish.",
                 "provider": "The sole catalog relay provider is destroyed.",
                 "storage": "Required mission storage is down and no action repairs it."}


def c1_split(split: str, count: int, seed: int, exclude: tuple[str, ...] = ()) -> tuple[Scenario, ...]:
    """Scenario VARIANTS of the one 5-UAV topology (not independent systems).
    Shares per 24: r1_lost 8 (1/3), r2_lost 4 (1/6), gray 6 (1/4), working 3 (1/8), blocked 3 (1/8)."""
    group = ("train", "validation", "development_eval").index(split)
    rng = Random(seed + 7919 * group)
    cases, index = [], -1
    while len(cases) < count:
        index += 1
        family = C1_CYCLE[index % len(C1_CYCLE)]
        durations = Durations(bootstrap=rng.choice((2., 2.5, 3.)), route_activation=rng.choice((.5, 1., 1.5)),
                              relay_reassignment=rng.choice((1., 1.5, 2.)),
                              task_reassignment=rng.choice((.5, 1.)), service_configuration=rng.choice((.5, 1.)))
        common = dict(relay_energy=rng.randint(2, 4), failure_time=0, durations=durations, horizon=14,
                      seed_delay=rng.choice((1., 2., 3.)), relay_weight=rng.choice((2, 3, 4)),
                      remove_telemetry=rng.random() < .25, fail_downlink=rng.random() < .25)
        route, assigned = rng.random() < .5, rng.choice((("R1",), ("R1", "R2")))
        reconstruct, reason = False, None
        if family == "r1_lost":
            reconstruct = True
            variant = C1Variant(route_active=route, extra_dependency=False, assignments=assigned, **common)
        elif family == "r2_lost":
            variant = C1Variant(route_active=route, extra_dependency=False, assignments=("R1",),
                                lost_role="R2", **common)
        elif family == "gray_cooperation":
            variant = C1Variant(route_active=False, extra_dependency=True, assignments=("R1",), **common)
        elif family == "agent_working":
            variant = C1Variant(route_active=True, extra_dependency=rng.random() < .5, assignments=("R2",), **common)
        else:
            block = rng.choice(tuple(BLOCK_REASONS))
            reason = BLOCK_REASONS[block]
            variant = C1Variant(route_active=True, extra_dependency=rng.random() < .5, assignments=("R1",),
                                permanent_block=block, **{**common, "relay_energy": 0 if block == "energy"
                                                          else common["relay_energy"]})
        if family not in exclude:
            cases.append(Scenario(f"{split}-{index:03d}-{family}", reconstruct, variant, reason))
    return tuple(cases)


# ---------------------------------------------------------------- Experiment D (PLAN-D-agent-dependencies.md)
D_SEEN = (("R1", "radio"), ("R1", "compute"), ("R2", "radio"))
D_UNSEEN = (("R1", "power"), ("R2", "compute"), ("R2", "power"))
D_ARMS = ("COHEAL_QMIX", "COHEAL_NO_DEP", "MATRA_ADAPTED", "QMIX", "GDRR_IMMORTAL")
D_CYCLE = ("prereq_seen", "prereq_unseen", "decoy", "prereq_seen", "prereq_unseen", "decoy",
           "prereq_unseen", "prereq_seen")
D_TRAIN_CYCLE = ("prereq_seen", "decoy", "prereq_seen")


def d_split(split: str, count: int, seed: int) -> tuple[Scenario, ...]:
    """Agent-own-prerequisite cases. The ASSIGNED agent loses one of its own host-local
    prerequisites (radio, compute, power) and stays alive (gray); the healthy peer can take the
    task over. Decoys: the same draw with nothing failed. Train/validation use only the 3 SEEN
    (role, prerequisite) combinations; development-eval adds the 3 UNSEEN ones (18/18/12 of 48)."""
    group = ("train", "validation", "development_eval").index(split)
    rng = Random(seed + 7919 * group)
    cycle = D_CYCLE if split == "development_eval" else D_TRAIN_CYCLE
    cases = []
    for index in range(count):
        family = cycle[index % len(cycle)]
        durations = Durations(bootstrap=rng.choice((2., 2.5, 3.)), route_activation=rng.choice((.5, 1., 1.5)),
                              relay_reassignment=rng.choice((1., 1.5, 2.)),
                              task_reassignment=rng.choice((.5, 1.)), service_configuration=rng.choice((.5, 1.)))
        combo = rng.choice(D_UNSEEN if family == "prereq_unseen" else D_SEEN)
        gray = combo if family != "decoy" else ("", "")
        variant = DVariant(route_active=True, extra_dependency=False, assignments=(combo[0],),
                           relay_energy=rng.randint(2, 4), failure_time=0, durations=durations, horizon=14,
                           gray_role=gray[0], gray_prerequisite=gray[1])
        cases.append(Scenario(f"{split}-{index:03d}-{family}", False, variant, None))
    return tuple(cases)


def parent_suite(suite: str) -> str:
    """The development suite whose generator (and frozen checkpoints) a held-out suite uses."""
    return HELDOUT[suite][0] if suite in HELDOUT else suite


def suite_splits(suite: str, spec: BaselineSpec) -> dict:
    kind = parent_suite(suite)
    if kind == "base":
        make = lambda split, count, exclude: baseline_split(split, count, spec.scenario_seed, exclude, True)
    elif kind == "d":
        make = lambda split, count, exclude: d_split(split, count, spec.scenario_seed)
    else:
        make = lambda split, count, exclude: c1_split(split, count, spec.scenario_seed, exclude)
    return {"train": make("train", spec.train_cases, spec.train_exclude),
            "validation": make("validation", spec.validation_cases, spec.train_exclude),
            "development_eval": make("development_eval", spec.evaluation_cases, ())}


def manifest_sha(spec: BaselineSpec, splits: dict) -> str:
    manifest = {name: [asdict(case) | {"variant": {**asdict(case.variant), "durations": asdict(case.variant.durations),
                                                   "variant_type": type(case.variant).__name__}}
                       for case in cases] for name, cases in splits.items()}
    return sha256(json.dumps({"spec": asdict(spec), "manifest": manifest}, sort_keys=True,
                             default=str).encode()).hexdigest()


def family(case) -> str:
    return case.name.split("-", 2)[-1]


# ---------------------------------------------------------------- evaluation helpers
SLIM = ("mission_loss", "recovery_success", "horizon_capped_recovery_seconds", "rejections",
        "communication_bytes", "energy")


def _slim(metrics: dict) -> dict:
    return {key: metrics[key] for key in SLIM}


def per_family(results: dict, cases) -> dict:
    """{family: {"loss": mean loss, "recovered": k, "n": recoverable count}} over recoverable cases."""
    out = {}
    for case in cases:
        if case.impossible_reason:
            continue
        item = out.setdefault(family(case), {"losses": [], "recovered": 0, "n": 0})
        item["losses"].append(results[case.name]["mission_loss"])
        item["recovered"] += bool(results[case.name]["recovery_success"])
        item["n"] += 1
    return {name: {"loss": mean(v["losses"]), "recovered": v["recovered"], "n": v["n"]} for name, v in out.items()}


def collapsed(families: dict, rule_families: dict, excluded: tuple[str, ...] = ()) -> list[str]:
    """Families (that the dependency rule recovers fully) where fewer than half are recovered."""
    return sorted(name for name, value in families.items()
                  if name not in excluded and name in rule_families
                  and rule_families[name]["recovered"] == rule_families[name]["n"]
                  and value["recovered"] < value["n"] / 2)


def _qmix_greedy(network, cases, opts, seed) -> dict:
    return {case.name: play(case.environment(**opts), "qmix", seed, network=network)[1] for case in cases}


def _central_greedy(network, placement, cases, opts, seed) -> dict:
    return {case.name: play(case.environment(**opts), "central", seed,
                            central=CentralController(network, placement))[1] for case in cases}


def rule_results(suite: str, setting: str) -> dict:
    """Deterministic rule arms on validation and development-eval (no training)."""
    spec = make_spec(suite, setting)
    splits = suite_splits(suite, spec)
    out = {}
    for arm, mode in RULES.items():
        for split in ("validation", "development_eval"):
            out.setdefault(arm, {})[split] = {
                case.name: _slim(play(case.environment(**options(mode, spec, arm)), "rule", spec.evaluation_seed)[1])
                for case in splits[split]}
    return out


# ---------------------------------------------------------------- training
def _checkpoint_row(episode, validation, cases) -> dict:
    families = per_family(validation, cases)
    return {"episode": episode, "families": families,
            "worst_family_loss": max(v["loss"] for v in families.values()),
            "validation_loss": mean(validation[c.name]["mission_loss"] for c in cases if not c.impossible_reason),
            "validation_recovered": sum(v["recovered"] for v in families.values())}


def _better(row, best) -> bool:
    key = (row["worst_family_loss"], row["validation_loss"], row["episode"])
    return best is None or key < best[0]


def train_unit(suite: str, setting: str, arm: str, config_name: str, seed: int, root: Path, log=None,
               episodes: int = 1200) -> dict:
    spec = make_spec(suite, setting, episodes)
    splits = suite_splits(suite, spec)
    config = configs_for(CONFIG_SOURCE.get(arm, ABLATION_SOURCE if arm in ABLATIONS else arm))[config_name]
    validation_cases = splits["validation"]
    torch.manual_seed(seed)
    start = perf_counter()
    best, history = None, []
    if arm in GDRR:
        placement, opts = GDRR[arm], options(GDRR_MASK, spec, arm)
        reference = splits["train"][0].environment(**opts)
        network = HierarchicalPolicy(len(reference.observation_fields), config)
        generator = torch.Generator().manual_seed(seed)
        learner = PPO(network, config, generator=torch.Generator().manual_seed(seed + 1))
        sampler = CentralController(network, placement, sample=True, generator=generator)
        batch = []
        greedy = lambda net, cases: _central_greedy(net, placement, cases, opts, spec.evaluation_seed)
    else:
        opts, kind, _ = learned_setup(arm, spec)
        reference = splits["train"][0].environment(**opts)
        state_fields = tuple(central_features(reference, reference.get_global_state()))
        network = _network(kind, reference, config)
        learner = QMIX(len(reference.observation_fields), len(state_fields), len(ACTIONS), len(ROLES),
                       config, agent=network)
        network = learner.agent
        replay = EpisodeReplay(config.replay_size, seed)
        greedy = lambda net, cases: _qmix_greedy(net, cases, opts, spec.evaluation_seed)
    for episode in range(1, spec.episodes + 1):
        case = splits["train"][(episode - 1) % len(splits["train"])]
        if arm in GDRR:
            batch += _episode(case.environment(**opts), sampler, config)
            if len(batch) >= config.batch_decisions:
                learner.update(batch, progress=(episode - 1) / spec.episodes)
                batch = []
        else:
            record, _ = play(case.environment(**opts), "qmix", seed + 2 * (episode - 1),
                             network=network, epsilon=config.epsilon(episode - 1), record=True)
            replay.append(replace(record, label=case.name))
            if len(replay) >= config.batch_size:
                learner.train_batch(replay.sample(config.batch_size))
        if episode % spec.validation_interval and episode != spec.episodes:
            continue
        row = _checkpoint_row(episode, greedy(network, validation_cases), validation_cases)
        history.append(row)
        if _better(row, best):
            best = ((row["worst_family_loss"], row["validation_loss"], episode), episode,
                    deepcopy(network.state_dict()))
        if log is not None:
            log(f"{arm} {config_name} seed {seed} ep {episode}: worst-family {row['worst_family_loss']:.3f} "
                f"overall {row['validation_loss']:.3f} recovered {row['validation_recovered']}")
    seconds = perf_counter() - start
    if arm in GDRR:
        selected = HierarchicalPolicy(len(reference.observation_fields), config)
    else:
        selected = _network(kind, reference, config)
    selected.load_state_dict(best[2])
    evaluation = greedy(selected, splits["development_eval"])
    tail = [row["worst_family_loss"] for row in history[-LAST_K:]]
    before = [row["worst_family_loss"] for row in history[-2 * LAST_K:-LAST_K]]
    return {"suite": suite, "setting": setting, "arm": arm, "config": config_name, "seed": seed,
            "config_values": asdict(config), "selected_episode": best[1],
            "selected_validation": next(row for row in history if row["episode"] == best[1]),
            "history": history, "last5_worst_family_mean": mean(tail),
            "previous5_worst_family_mean": mean(before) if before else None,
            "optimizer_updates": learner.updates,
            "samples_per_update": (learner.samples / learner.updates if arm in GDRR and learner.updates
                                   else config.batch_size if arm not in GDRR else None),
            "ppo_early_stops": getattr(learner, "early_stops", None),
            "training_seconds": seconds, "parameters": sum(p.numel() for p in selected.parameters()),
            "evaluation": {name: _slim(metrics) for name, metrics in evaluation.items()},
            "state_dict": best[2]}


def unit_path(root: Path, suite: str, setting: str, arm: str, config: str, seed: int) -> Path:
    return root / f"{suite}-{setting}" / "runs" / f"{arm}-{config}-seed{seed}.json"


def run_units(root: Path, suite: str, setting: str, arms, config_names, seeds, progress=None,
              episodes: int = 1200) -> list[Path]:
    """Resumable: a finished unit (its JSON exists) is skipped. Writes rules.json once."""
    folder = root / f"{suite}-{setting}"
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    (folder / "logs").mkdir(exist_ok=True)
    (folder / "checkpoints").mkdir(exist_ok=True)
    spec = make_spec(suite, setting, episodes)
    meta = folder / "suite.json"
    sha = manifest_sha(spec, suite_splits(suite, spec))
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["manifest_sha256"] != sha:
        raise ValueError("Existing results were produced on a different case manifest")
    meta.write_text(json.dumps({"suite": suite, "setting": setting, "spec": asdict(spec),
                                "manifest_sha256": sha}, indent=2, default=str), encoding="utf-8")
    if not (folder / "rules.json").exists():
        (folder / "rules.json").write_text(json.dumps(rule_results(suite, setting)), encoding="utf-8")
    done = []
    for arm in arms:
        for config in config_names:
            for seed in seeds:
                path = unit_path(root, suite, setting, arm, config, seed)
                if path.exists():
                    if progress:
                        progress(f"skip {path.name} (exists)")
                    done.append(path)
                    continue
                log_path = folder / "logs" / f"{arm}-{config}-seed{seed}.log"
                with log_path.open("w", encoding="utf-8") as handle:
                    def log(message):
                        handle.write(message + "\n"); handle.flush()
                        if progress:
                            progress("  " + message)
                    if progress:
                        progress(f"training {suite}-{setting} {arm} {config} seed {seed}")
                    result = train_unit(suite, setting, arm, config, seed, root, log, episodes)
                torch.save({k: result[k] for k in ("arm", "config", "seed", "selected_episode", "state_dict")},
                           folder / "checkpoints" / f"{arm}-{config}-seed{seed}.pt")
                result.pop("state_dict")
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, default=str), encoding="utf-8")
                tmp.replace(path)        # atomic: a half-written unit never counts as finished
                done.append(path)
    return done


def frozen_policy(arm: str, config_name: str, spec: BaselineSpec, splits: dict):
    """(empty network, greedy evaluator) built exactly as ``train_unit`` builds them."""
    config = configs_for(CONFIG_SOURCE.get(arm, ABLATION_SOURCE if arm in ABLATIONS else arm))[config_name]
    if arm in GDRR:
        placement, opts = GDRR[arm], options(GDRR_MASK, spec, arm)
        reference = splits["train"][0].environment(**opts)
        network = HierarchicalPolicy(len(reference.observation_fields), config)
        return network, lambda net, cases: _central_greedy(net, placement, cases, opts, spec.evaluation_seed)
    opts, kind, _ = learned_setup(arm, spec)
    reference = splits["train"][0].environment(**opts)
    return _network(kind, reference, config), lambda net, cases: _qmix_greedy(net, cases, opts,
                                                                              spec.evaluation_seed)


def frozen_evaluate(root: Path, suite: str, setting: str, arm: str, config_name: str, seed: int,
                    spec: BaselineSpec, splits: dict, cases) -> tuple[dict, str]:
    """Greedy results of the SAVED checkpoint of a development unit on ``cases``, and the checkpoint's SHA-256."""
    path = root / f"{suite}-{setting}" / "checkpoints" / f"{arm}-{config_name}-seed{seed}.pt"
    network, greedy = frozen_policy(arm, config_name, spec, splits)
    network.load_state_dict(torch.load(path)["state_dict"])
    return ({name: _slim(metrics) for name, metrics in greedy(network, cases).items()},
            sha256(path.read_bytes()).hexdigest())


def evaluate_heldout(root: Path, suite: str, setting: str, arms_configs: dict, seeds, progress=None) -> list[Path]:
    """Step 4: evaluate each frozen development checkpoint ONCE on the held-out suite's evaluation cases.
    Writes ``root/<suite>-<setting>/runs/*.json`` in the unit format (so ``summarize_setting`` works unchanged);
    training metadata is copied from the development unit. Resumable; refuses a changed held-out manifest."""
    if suite not in HELDOUT:
        raise ValueError("Not a held-out suite")
    parent = parent_suite(suite)
    spec = make_spec(suite, setting)
    splits = suite_splits(suite, spec)
    folder = root / f"{suite}-{setting}"
    (folder / "runs").mkdir(parents=True, exist_ok=True)
    sha = manifest_sha(spec, splits)
    meta = folder / "suite.json"
    if meta.exists() and json.loads(meta.read_text(encoding="utf-8"))["manifest_sha256"] != sha:
        raise ValueError("Existing held-out results were produced on a different case manifest")
    meta.write_text(json.dumps({"suite": suite, "parent": parent, "setting": setting, "spec": asdict(spec),
                                "manifest_sha256": sha}, indent=2, default=str), encoding="utf-8")
    if not (folder / "rules.json").exists():
        (folder / "rules.json").write_text(json.dumps(rule_results(suite, setting)), encoding="utf-8")
    done = []
    for arm, config_name in arms_configs.items():
        for seed in seeds:
            path = unit_path(root, suite, setting, arm, config_name, seed)
            if path.exists():
                done.append(path)
                continue
            source = unit_path(root, parent, setting, arm, config_name, seed)
            unit = json.loads(source.read_text(encoding="utf-8"))
            evaluation, checkpoint_sha = frozen_evaluate(root, parent, setting, arm, config_name, seed, spec,
                                                         splits, splits["development_eval"])
            unit.pop("history", None)
            unit.update({"suite": suite, "evaluation": evaluation, "frozen_from": f"{parent}-{setting}",
                         "checkpoint_sha256": checkpoint_sha})
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(unit, default=str), encoding="utf-8")
            tmp.replace(path)
            done.append(path)
            if progress:
                progress(f"held-out {suite}-{setting} {arm} {config_name} seed {seed}: done")
    return done


def load_units(root: Path, suite: str, setting: str) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((root / f"{suite}-{setting}" / "runs").glob("*.json"))]


# ---------------------------------------------------------------- Stage 1
def _rule_families(root: Path, suite: str, setting: str, split: str) -> tuple[dict, tuple]:
    spec = make_spec(suite, setting)
    splits = suite_splits(suite, spec)
    rules = json.loads((root / f"{suite}-{setting}" / "rules.json").read_text(encoding="utf-8"))
    return per_family(rules["RULE_DEPENDENCY"][split], splits[split]), splits


def stage1_choose(root: Path) -> dict:
    """Per arm: lowest mean last-5 worst-family validation loss (development-eval never used)."""
    units = load_units(root, "base", "R")
    rule_validation, _ = _rule_families(root, "base", "R", "validation")
    choice = {"rule": "lowest mean over seeds of mean worst-family validation loss over the last 5 checkpoints; "
                      "tie: fewer validation collapses, then the reference config",
              "arms": {}}
    for arm in STAGE1_ARMS:
        rows = {}
        for config in configs_for(arm):
            runs = [u for u in units if u["arm"] == arm and u["config"] == config and u["seed"] in STAGE1_SEEDS]
            if len(runs) != len(STAGE1_SEEDS):
                rows[config] = {"complete": False, "seeds_done": len(runs)}
                continue
            collapses = sum(bool(collapsed(u["selected_validation"]["families"], rule_validation)) for u in runs)
            improving = [u for u in runs if u["previous5_worst_family_mean"]
                         and u["last5_worst_family_mean"] < .9 * u["previous5_worst_family_mean"]]
            rows[config] = {"complete": True, "score": mean(u["last5_worst_family_mean"] for u in runs),
                            "score_per_seed": {u["seed"]: u["last5_worst_family_mean"] for u in runs},
                            "validation_collapses": collapses,
                            "selected_episodes": {u["seed"]: u["selected_episode"] for u in runs},
                            "optimizer_updates": {u["seed"]: u["optimizer_updates"] for u in runs},
                            "samples_per_update": mean(u["samples_per_update"] or 0 for u in runs),
                            "still_improving_seeds": sorted(u["seed"] for u in improving),
                            "possibly_undertrained": len(improving) * 2 > len(runs)}
        complete = {c: r for c, r in rows.items() if r["complete"]}
        reference = next(iter(configs_for(arm)))
        if len(complete) < len(rows):
            chosen, reason = None, "incomplete"
        elif all(r["validation_collapses"] >= 2 for r in complete.values()):
            chosen, reason = reference, "stop rule: >=2/5 validation collapses under every config; keeps reference"
        else:
            order = list(configs_for(arm))
            chosen = min(complete, key=lambda c: (complete[c]["score"], complete[c]["validation_collapses"],
                                                  order.index(c)))
            reason = "lowest score"
        choice["arms"][arm] = {"chosen": chosen, "reason": reason, "configs": rows}
    for arm, source in CONFIG_SOURCE.items():
        choice["arms"][arm] = {"chosen": choice["arms"][source]["chosen"], "reason": f"inherits {source}"}
    return choice


# ---------------------------------------------------------------- statistics
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def t_interval(values: list[float]) -> list[float] | None:
    if len(values) < 2:
        return None
    half = T95.get(len(values) - 1, 1.96) * stdev(values) / sqrt(len(values))
    return [mean(values) - half, mean(values) + half]


def two_level_bootstrap(lhs: dict, rhs: dict, cases: list[str], metric: str, replicates: int, seed: int):
    """lhs/rhs: {seed: {case: metrics}}. Resample seeds within each arm, then cases (paired)."""
    rng = Random(seed)
    left, right = list(lhs), list(rhs)
    estimates = []
    for _ in range(replicates):
        ls = [rng.choice(left) for _ in left]
        rs = [rng.choice(right) for _ in right]
        picked = [rng.choice(cases) for _ in cases]
        estimates.append(mean(mean(float(lhs[s][c][metric]) for s in ls) - mean(float(rhs[s][c][metric]) for s in rs)
                              for c in picked))
    estimates.sort()
    return [estimates[int(.025 * replicates)], estimates[int(.975 * replicates) - 1]]


# ---------------------------------------------------------------- Stage 2 report additions (report code only)
WITHIN = 0.3          # "within 0.3 of the rule's level" (worst-family loss <= rule level + 0.3)
ARM_LABELS = {
    **{arm: "adapted, possibly under-trained at this budget; P1-P3 collapsed to a fixed policy" for arm in GDRR},
    "COHEAL_NO_DEP_MASK": "ablation: COHEAL_QMIX with the liveness mask (own prerequisites ignored by the mask)",
    "COHEAL_NO_DEP_OBS": "ablation: COHEAL_QMIX with `operational` from liveness",
    "COHEAL_NO_DEP": "ablation: COHEAL_QMIX with liveness mask and liveness `operational` (GRU; MATRA-like)",
    "COHEAL_NO_SEED": "ablation: COHEAL_QMIX without its Recovery Seed (other arms keep theirs)",
    "MATRA_ADAPTED": "\"no prerequisite edges, masking kept\" ablation in the learned setting (also differs from "
                     "COHEAL_QMIX in agent network, DAN vs GRU, and in its Stage-1 config; not a single-factor "
                     "ablation)",
}
OBSERVATION_DEFINITIONS = {
    "operational": {
        "liveness": "1 if the role's host is alive and reporting and its process is enabled (its own relay, "
                    "compute and power prerequisites are ignored); 0 if the host is down or the process is "
                    "disabled; UNKNOWN if the host is not heard from",
        "dependency": "1 only if the role's own prerequisites (relay, compute, power) are satisfied in the "
                      "delivered view; 0 if the host is down or the process is disabled; UNKNOWN otherwise "
                      "(including a gray failure)"},
    "mask": {
        "none": "only local process facts: authorized and not busy; infeasible commands are rejected by the simulator",
        "liveness": "authorized, not busy, and the action's infrastructure constraints (e.g. relay provider links "
                    "and energy) hold in the delivered view; the acting role's own prerequisites are ignored",
        "dependency": "as liveness, plus the acting role's own prerequisites must hold in the delivered view"},
}


def seed_stats(values: dict, level: float) -> dict:
    """Per-seed values, median, and how many seeds are within WITHIN of ``level`` (below it counts too)."""
    from statistics import median
    within = sum(v <= level + WITHIN + 1e-9 for v in values.values())
    return {"per_seed": values, "median": median(values.values()) if values else None,
            "within": within, "n": len(values), "fraction_within": within / len(values) if values else None}


def worst_family(families: dict) -> tuple[str, float]:
    name = max(families, key=lambda k: families[k]["loss"])
    return name, families[name]["loss"]


def observation_audit(spec: BaselineSpec, case, arms) -> dict:
    """What each arm sees: the field list, how `operational` and the mask are built, Seeds (no training)."""
    out = {}
    for arm in arms:
        if arm in GDRR:
            opts, kind = options(GDRR_MASK, spec, arm), "hierarchical PPO"
        else:
            opts, kind, _ = learned_setup(arm, spec)
            kind = kind.upper()
        env = case.environment(**opts)
        out[arm] = {"fields": len(env.observation_fields), "field_sha256": sha256(
                        "\n".join(env.observation_fields).encode()).hexdigest()[:16],
                    "operational": env.operational_feature, "mask": env.mask_mode, "seeds": opts["seed_enabled"],
                    "input": ("both agents' observations (zeros if unreachable) + 2 reach flags" if arm in GDRR
                              else "its own observation"),
                    "network": kind}
    return {"arms": out, "identical_fields": len({v["field_sha256"] for v in out.values()}) <= 1}


def summarize_setting(root: Path, suite: str, setting: str, choice: dict, seeds: tuple[int, ...],
                      replicates: int = 10000) -> dict:
    spec = make_spec(suite, setting)
    splits = suite_splits(suite, spec)
    cases = splits["development_eval"]
    tags = {case.name: case_tags(case) | {"family": family(case)} for case in cases}
    rules = json.loads((root / f"{suite}-{setting}" / "rules.json").read_text(encoding="utf-8"))
    rule_dev = per_family(rules["RULE_DEPENDENCY"]["development_eval"], cases)
    units = load_units(root, suite, setting)
    unseen = spec.train_exclude
    rule_val_name, rule_val_level = worst_family(per_family(rules["RULE_DEPENDENCY"]["validation"],
                                                            splits["validation"]))
    rule_dev_name, rule_dev_level = worst_family(rule_dev)
    per_arm, report = {}, {"suite": suite, "setting": setting, "seeds": list(seeds), "arms": {}, "groups": {},
                           "rule_level": {"validation": {"family": rule_val_name, "loss": rule_val_level},
                                          "development": {"family": rule_dev_name, "loss": rule_dev_level},
                                          "within": WITHIN}}
    for arm, info in choice["arms"].items():
        chosen = [u for u in units if u["arm"] == arm and u["config"] == info["chosen"] and u["seed"] in seeds]
        if not chosen:
            continue
        per_arm[arm] = {u["seed"]: u["evaluation"] for u in chosen}
        report["arms"][arm] = {
            "config": info["chosen"], "seeds": sorted(u["seed"] for u in chosen),
            "selected_episode": {u["seed"]: u["selected_episode"] for u in chosen},
            "per_seed_loss": {u["seed"]: mean(u["evaluation"][c.name]["mission_loss"] for c in cases) for u in chosen},
            "collapsed_seeds": {u["seed"]: collapsed(per_family(u["evaluation"], cases), rule_dev, unseen)
                                for u in chosen if collapsed(per_family(u["evaluation"], cases), rule_dev, unseen)},
            "optimizer_updates": {u["seed"]: u["optimizer_updates"] for u in chosen},
            "training_seconds": {u["seed"]: u["training_seconds"] for u in chosen}}
        report["arms"][arm]["collapse_count"] = len(report["arms"][arm]["collapsed_seeds"])
        report["arms"][arm]["per_seed_loss_ci95"] = t_interval(list(report["arms"][arm]["per_seed_loss"].values()))
        report["arms"][arm]["per_seed_loss_median"] = seed_stats(report["arms"][arm]["per_seed_loss"], 0)["median"]
        report["arms"][arm]["worst_family"] = {
            "validation_selected_checkpoint": seed_stats(
                {u["seed"]: u["selected_validation"]["worst_family_loss"] for u in chosen}, rule_val_level),
            "development": seed_stats(
                {u["seed"]: worst_family(per_family(u["evaluation"], cases))[1] for u in chosen}, rule_dev_level)}
        report["arms"][arm]["label"] = ARM_LABELS.get(arm, "")
    for arm in RULES:
        per_arm[arm] = {0: rules[arm]["development_eval"]}
    groups = {"all": lambda t: True, "recoverable": lambda t: t["recoverable"]}
    for name in sorted({t["family"] for t in tags.values()}):
        groups[f"family={name}"] = lambda t, n=name: t["family"] == n
    contrasts = [("COHEAL_QMIX", other) for other in per_arm if other != "COHEAL_QMIX"]
    contrasts += [(a, b) for a, b in (("GDRR_ON_R1", "GDRR_IMMORTAL"), ("GDRR_REPLICATED", "GDRR_ON_R1"),
                                      ("GDRR_PROTECTED_TL", "GDRR_IMMORTAL")) if a in per_arm and b in per_arm]
    for group, keep in groups.items():
        names = [c.name for c in cases if keep(tags[c.name])]
        entry = {"n_cases": len(names), "unseen_in_training": group.removeprefix("family=") in unseen,
                 "arms": {}, "contrasts": {}}
        for arm, by_seed in per_arm.items():
            seed_means = {s: mean(float(by_seed[s][n]["mission_loss"]) for n in names) for s in by_seed}
            entry["arms"][arm] = {"loss": mean(seed_means.values()),
                                  "per_seed_ci95": t_interval(list(seed_means.values())),
                                  "per_seed": seed_means if arm not in RULES else None,
                                  "median": seed_stats(seed_means, 0)["median"],
                                  "recovered": mean(mean(float(by_seed[s][n]["recovery_success"]) for n in names)
                                                    for s in by_seed)}
        rule_loss = entry["arms"]["RULE_DEPENDENCY"]["loss"]
        entry["learned_arms_better_than_rule"] = sorted(arm for arm, value in entry["arms"].items()
                                                        if arm not in RULES and value["loss"] < rule_loss - 1e-9)
        for lhs, rhs in contrasts:
            if "COHEAL_QMIX" not in per_arm and lhs == "COHEAL_QMIX":
                continue
            diffs = [mean(float(per_arm[lhs][s][n]["mission_loss"]) for s in per_arm[lhs])
                     - mean(float(per_arm[rhs][s][n]["mission_loss"]) for s in per_arm[rhs]) for n in names]
            entry["contrasts"][f"{lhs}-minus-{rhs}"] = {
                "mean_difference": mean(diffs),
                "two_level_ci95": two_level_bootstrap(per_arm[lhs], per_arm[rhs], names, "mission_loss",
                                                      replicates, 17),
                "case_wins_ties_losses": [sum(d < -1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs),
                                          sum(d > 1e-9 for d in diffs)]}
        report["groups"][group] = entry
    report["manifest_sha256"] = manifest_sha(spec, splits)
    report["observations"] = observation_audit(spec, splits["validation"][0], list(report["arms"]))
    return report


def _observation_section(report: dict) -> list[str]:
    audit = report.get("observations")
    if not audit:
        return []
    lines = ["## What each arm observes", "",
             f"Every arm's observation vector has the same field list: **{audit['identical_fields']}** "
             "(links between reporters, task up/assigned, per-node energy, report age and own-host flag, action "
             "quotes, the peer's route advertisement, plus `operational`, `authorized`, `busy`, `ai_health`). "
             + ("Suite d adds 6 fields: the delivered status of each agent's own radio, compute and power. "
                if parent_suite(report.get("suite", "")) == "d" else "No arm has a compute-status field. ")
             + "All arms get the same delivered evidence; they differ only in "
             "how `operational` and the mask are built, the input and the network.", "",
             "| arm | fields | `operational` | mask | input | network | Seeds |", "|---|---|---|---|---|---|---|"]
    for arm, value in audit["arms"].items():
        lines.append(f"| {arm} | {value['fields']} | {value['operational']} | {value['mask']} | {value['input']} | "
                     f"{value['network']} | {'yes' if value['seeds'] else 'no'} |")
    lines += ["", "Definitions:"]
    lines += [f"- `operational` = {kind}: {text}" for kind, text in OBSERVATION_DEFINITIONS["operational"].items()]
    lines += [f"- mask = {kind}: {text}" for kind, text in OBSERVATION_DEFINITIONS["mask"].items()]
    lines += ["", "MATRA_ADAPTED is the \"no prerequisite edges, masking kept\" ablation in the learned setting. "
              "It also differs from COHEAL_QMIX in agent network (DAN vs GRU) and in its Stage-1 config, so it is "
              "not a single-factor ablation.", ""]
    return lines


def _level_section(report: dict) -> list[str]:
    level = report["rule_level"]
    within = level["within"]
    lines = ["## Worst-family loss per seed vs the rule's level", "",
             f"The rule's level = RULE_DEPENDENCY's worst-family loss: validation {level['validation']['loss']:.3f} "
             f"({level['validation']['family']}), development {level['development']['loss']:.3f} "
             f"({level['development']['family']}). It is the rule's level, **not** a proven best attainable level: "
             "learned arms can beat the rule in single families (see `learned arms better than the rule` per "
             f"family below). 'Within' = worst-family loss <= rule level + {within} (lower also counts).", "",
             "| arm | validation (selected checkpoint) per seed | median | within | development per seed | median "
             "| within |", "|---|---|---|---|---|---|---|"]
    for arm, value in report["arms"].items():
        v, d = value["worst_family"]["validation_selected_checkpoint"], value["worst_family"]["development"]
        lines.append(f"| {arm} | " + ", ".join(f"{s}:{x:.2f}" for s, x in v["per_seed"].items())
                     + f" | {v['median']:.3f} | {v['within']}/{v['n']} | "
                     + ", ".join(f"{s}:{x:.2f}" for s, x in d["per_seed"].items())
                     + f" | {d['median']:.3f} | {d['within']}/{d['n']} |")
    on_r1 = report["arms"].get("GDRR_ON_R1")
    if on_r1 and on_r1["worst_family"]["validation_selected_checkpoint"]["within"] == 0:
        lines += ["", "GDRR_ON_R1 has 0 seeds within: this follows from its placement (its controller is "
                  "co-hosted with R1 and is lost with it). In Stage 1 no GDRR_ON_R1 checkpoint went below 5.44 "
                  "worst-family validation loss."]
    return lines + [""]


def render(report: dict, title: str, note: str = "") -> str:
    data = ("HELD-OUT data (frozen checkpoints, evaluated once; FREEZE.md)" if report.get("suite") in HELDOUT
            else "development data")
    lines = [f"# {title}", "", *([f"**Note:** {note}", ""] if note else []), f"Suite `{report['suite']}`, setting `{report['setting']}`, seeds {report['seeds']}. "
             f"SYNTHETIC; {data}. Negative Δ = left arm better (mission loss).", "",
             f"Manifest `{report['manifest_sha256'][:16]}…`", "", "## Arms", "",
             "| arm | config | seeds | per-seed loss | median | 95% CI across seeds | collapses | selected episodes |",
             "|---|---|---|---|---|---|---|---|"]
    for arm, value in report["arms"].items():
        ci = value["per_seed_loss_ci95"]
        label = f" ({value['label']})" if value.get("label") else ""
        lines.append(f"| {arm}{label} | {value['config']} | {len(value['seeds'])} | "
                     + ", ".join(f"{s}:{v:.2f}" for s, v in value["per_seed_loss"].items())
                     + f" | {value['per_seed_loss_median']:.3f}"
                     + f" | {'n/a' if ci is None else f'[{ci[0]:.2f}, {ci[1]:.2f}]'} | {value['collapse_count']} "
                     f"{value['collapsed_seeds'] or ''} | {value['selected_episode']} |")
    lines += [""] + _level_section(report) + _observation_section(report)
    for group, entry in report["groups"].items():
        flag = " (UNSEEN in training: generalisation result)" if entry["unseen_in_training"] else ""
        lines += ["", f"## {group} ({entry['n_cases']} cases){flag}", "",
                  "| arm | loss (seed-avg) | median | 95% CI across seeds | per seed | recovered |",
                  "|---|---|---|---|---|---|"]
        for arm, value in entry["arms"].items():
            ci = value["per_seed_ci95"]
            per_seed = ", ".join(f"{s}:{x:.2f}" for s, x in value["per_seed"].items()) if value.get("per_seed") else "-"
            lines.append(f"| {arm} | {value['loss']:.3f} | {value['median']:.3f} | "
                         f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | {per_seed} | "
                         f"{value['recovered']:.2f} |")
        if group.startswith("family=") and entry.get("learned_arms_better_than_rule"):
            lines += ["", "Learned arms better than the rule (RULE_DEPENDENCY) in this family: "
                      + ", ".join(entry["learned_arms_better_than_rule"]) + "."]
        lines += ["", "| contrast | mean Δ | two-level 95% CI (seeds, cases) | case W/T/L |", "|---|---|---|---|"]
        for name, value in entry["contrasts"].items():
            ci = value["two_level_ci95"]
            lines.append(f"| {name} | {value['mean_difference']:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
                         f"{'/'.join(map(str, value['case_wins_ties_losses']))} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- C1 preflight
def placement_equivalence(suite: str = "c1", setting: str = "R") -> dict:
    """Pre-declared check: are GDRR_PROTECTED_TL and GDRR_IMMORTAL controller statuses identical
    at every step of every C1 case under the deterministic rule policy?"""
    spec = make_spec(suite, setting)
    splits = suite_splits(suite, spec)
    differences = []
    for split, cases in splits.items():
        for case in cases:
            env = case.environment(**options("dependency", spec, None))
            observations, masks, done = env.reset(), env.get_available_actions(), False
            while not done:
                time = env.get_global_state(include_history=False)["time"]
                if controller_status(env, "protected") != controller_status(env, "immortal"):
                    differences.append({"split": split, "case": case.name, "time": time,
                                        "protected": controller_status(env, "protected")})
                joint = {r: resource_rule(observations[r], masks[r], env.observation_fields) for r in ROLES}
                observations, _, done, masks = env.step(joint)
    return {"identical": not differences, "differences": differences[:50], "n_differences": len(differences)}


def code_hashes() -> dict:
    root = Path(__file__).resolve().parents[1]
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in CODE_FILES}


def render_stage1(choice: dict) -> str:
    lines = ["# Step 3b Stage 1: configuration choice (SYNTHETIC; validation data only)", "",
             f"Rule: {choice['rule']}.", "",
             "| arm | config | score (mean last-5 worst-family val. loss) | per seed | val. collapses | updates (per seed) "
             "| samples/update | still improving (>10%) | chosen |", "|---|---|---|---|---|---|---|---|---|"]
    for arm, value in choice["arms"].items():
        for config, row in value.get("configs", {}).items():
            if not row["complete"]:
                lines.append(f"| {arm} | {config} | incomplete ({row['seeds_done']} seeds) | | | | | | |")
                continue
            lines.append(f"| {arm} | {config} | {row['score']:.3f} | "
                         + ", ".join(f"{s}:{v:.2f}" for s, v in row["score_per_seed"].items())
                         + f" | {row['validation_collapses']} | {list(row['optimizer_updates'].values())} | "
                         f"{row['samples_per_update']:.0f} | {row['still_improving_seeds'] or '-'}"
                         f"{' (possibly under-trained)' if row['possibly_undertrained'] else ''} | "
                         f"{'**yes**' if value['chosen'] == config else ''} |")
        lines.append(f"| {arm} | | | | | | | | reason: {value['reason']} |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- timing (added at review)
TIME_LIMIT_HOURS = 10.0
STAGE2_SETTING_SEEDS = {"A": 6, "B": 6, "C2": 6}
C1_ARM_FACTOR = 7 / 5                  # C1 trains 7 arms per seed; Stage 2 trains 5


def record_timing(root: Path, stage: str, seconds: float) -> dict:
    """Store the wall time of the first unit of a stage (the first record per stage is kept)."""
    if stage not in ("c2", "stage1_first_seed", "stage2_first_seed", "c1_first_seed"):
        raise ValueError("Unknown timing stage")
    path = root / "timing.json"
    timing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    timing.setdefault(stage, seconds)
    root.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
    return projection(timing)


def projection(timing: dict) -> dict:
    """Projected wall time (hours) for the whole Step 3b plan, from the best available measurements."""
    b = timing.get("stage1_first_seed")
    if b is None:
        return {"measured": timing, "projected_total_hours": None, "stage2_r_seeds": 8,
                "note": "no Stage-1 measurement yet"}
    per_stage2_seed = timing.get("stage2_first_seed", b / 4)
    per_c1_seed = timing.get("c1_first_seed", b / 4 * C1_ARM_FACTOR)
    others = sum(STAGE2_SETTING_SEEDS.values())
    def total(r_new_seeds):
        return (timing.get("c2", 0) + 5 * b + per_stage2_seed * (r_new_seeds + others) + per_c1_seed * 8) / 3600
    full = total(3)
    r_seeds = 8 if full <= TIME_LIMIT_HOURS else 6
    return {"measured": timing, "projected_total_hours": round(full, 2),
            "projected_total_hours_if_R6": round(total(1), 2), "stage2_r_seeds": r_seeds,
            "note": ("projection within the 10 h limit: Stage 2 R keeps 8 seeds" if r_seeds == 8 else
                     f"projected {full:.1f} h > 10 h: Stage 2 setting R reduced to 6 seeds (7, 19, 31, 43, 59, 71)")}
