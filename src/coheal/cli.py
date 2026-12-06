"""Command-line entry point for deterministic, *offline* feasibility examples."""

import argparse
import json
from pathlib import Path
from dataclasses import asdict, replace
from coheal.core.dependencies import operationally_available
from coheal.core.feasibility import evaluate_task
from coheal.core.network import Link
from coheal.reconstruction.authority import AuthorityPermits
from coheal.reconstruction.evaluate import evaluate_reconstruction
from coheal.scenarios.five_uav import make_five_uav_scenario
from coheal.scenarios.recovery_demo import run_recovery_demo
from coheal.scenarios.placement_demo import run_placement_demo
from coheal.scenarios.timeline_demo import run_timeline_demo
from coheal.scenarios.comparison_demo import run_comparison
from coheal.scenarios.learning_demo import run_learning_demo


def run_demo() -> dict[str, object]:
    scenario = make_five_uav_scenario()
    after_relay_failure = scenario.network.fail("D3")
    alternate_route = replace(after_relay_failure, links=after_relay_failure.links + (Link("D4", "D5"),))
    seed_partition = replace(scenario.network, links=tuple(
        link for link in scenario.network.links if link.source != "D5"
    ))
    shared_failure = replace(scenario.network, resources={
        **scenario.network.resources,
        "mission_state": replace(scenario.network.resources["mission_state"], operational=False),
    })
    with_permit = AuthorityPermits(frozenset({("R1", "D5")}))
    no_permit = AuthorityPermits()

    authorized = evaluate_reconstruction(
        after_relay_failure, scenario.seed, "D5", scenario.role,
        scenario.critical_actions, with_permit,
    )
    not_authorized = evaluate_reconstruction(
        after_relay_failure, scenario.seed, "D5", scenario.role,
        scenario.critical_actions, no_permit,
    )
    seed_failed = evaluate_reconstruction(
        after_relay_failure.fail("D5"), scenario.seed, "D5", scenario.role,
        scenario.critical_actions, with_permit,
    )
    unavailable_replacement = evaluate_reconstruction(
        after_relay_failure, scenario.seed, "D3", scenario.role,
        scenario.critical_actions, AuthorityPermits(frozenset({("R1", "D3")})),
    )
    availability = {
        name: {
            "R1": operationally_available(scenario.role, network),
            "S5": operationally_available(scenario.seed, network),
        }
        for name, network in (
            ("Normal operation", scenario.network),
            ("D3 down", after_relay_failure),
            ("D3 down with alternate route", alternate_route),
            ("S5 partitioned", seed_partition),
            ("Shared mission-state resource down", shared_failure),
        )
    }
    relay_recovery = {}
    for name, network in (("D3 down", after_relay_failure),
                          ("D3 down with alternate route", alternate_route)):
        task = evaluate_task(scenario.relay_recovery_task, (scenario.role,), network)
        assignment = task.assignments[0]
        relay_recovery[name] = {
            "task_id": task.task_id,
            "role_id": assignment.role_id,
            "assignment_infeasible": assignment.infeasible_assignment,
            "task_feasible": task.feasible,
            "actions": [
                {"action_id": action.action_id, "feasible": action.feasible,
                 "blockers": [asdict(check) for check in action.blockers]}
                for action in assignment.actions
            ],
        }
    return {
        "scope": "OFFLINE toy example: no action execution, no quorum protocol, no ns-3 or QMIX",
        "normal_R1_operational": operationally_available(scenario.role, scenario.network),
        "D3_down_R1_operational": operationally_available(scenario.role, after_relay_failure),
        "availability": availability,
        "relay_recovery": relay_recovery,
        "D3_down_seed_D5_with_EXPLICIT_simulated_authority": authorized.to_dict(),
        "D3_down_seed_D5_without_authority": not_authorized.to_dict(),
        "D3_and_D5_down": seed_failed.to_dict(),
        "replacement_host_down": unavailable_replacement.to_dict(),
        "recovery_sequences": run_recovery_demo(),
        "seed_placement": run_placement_demo(),
        "mission_timeline": run_timeline_demo(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CoHeal offline research scaffold")
    subcommands = parser.add_subparsers(dest="command", required=True)
    demo = subcommands.add_parser("demo", help="Run deterministic five-UAV example")
    demo.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    compare = subcommands.add_parser("compare", help="Run paired synthetic failover validation")
    mar = subcommands.add_parser("mar-compare", help="Compare active multi-agent redundancy")
    mar.add_argument("--json", action="store_true")
    mar.add_argument("--seed", type=int, default=7)
    architecture = subcommands.add_parser("architecture-compare", help="Run paired MAR, Seed and standby comparison")
    architecture.add_argument("--json", action="store_true")
    architecture.add_argument("--seed", type=int, default=7)
    search = subcommands.add_parser("mar-search", help="Run bounded five-UAV architecture search")
    mar_f = subcommands.add_parser("mar-f", help="Run controlled MAR-F equivalence and CPU profile")
    mar_f.add_argument("--experiment", type=Path, default=Path("artifacts/qmix-matra-stability"))
    mar_f.add_argument("--output", type=Path, default=Path("artifacts/mar-f"))
    search.add_argument("--output", type=Path, default=Path("artifacts/mar-e"))
    search.add_argument("--sample-count", type=int, default=18)
    search.add_argument("--seeds", type=int, nargs="+", default=(7, 19, 31))
    compare.add_argument("--json", action="store_true", help="Print machine-readable JSON")
    compare.add_argument("--random-seed", type=int, default=7)
    compare.add_argument("--suspicion-delay", type=float, default=1)
    learning = subcommands.add_parser("rl-demo", help="Run synthetic two-role environment episodes")
    learning.add_argument("--json", action="store_true")
    learning.add_argument("--seed", type=int, default=7)
    training = subcommands.add_parser("qmix-train", help="Train recurrent QMIX on CPU")
    training.add_argument("--output", type=Path, default=Path("artifacts/qmix"))
    training.add_argument("--episodes", type=int, default=64)
    training.add_argument("--seed", type=int, default=7)
    validation = subcommands.add_parser("qmix-validate", help="Run matched multi-seed reward ablation")
    diagnostics = subcommands.add_parser("qmix-diagnose", help="Run fixed-scenario learning diagnostics")
    stability = subcommands.add_parser("qmix-stability", help="Run matched MATRA-inspired QMIX experiments")
    stability.add_argument("--output", type=Path, default=Path("artifacts/qmix-stability"))
    stability.add_argument("--design", type=Path, required=True)
    stability.add_argument("--episodes", type=int, default=128)
    stability.add_argument("--ablation-episodes", type=int, default=64)
    reconstruction = subcommands.add_parser("qmix-reconstruct", help="Demonstrate an actual Seed policy handoff")
    reconstruction.add_argument("--experiment", type=Path, required=True)
    reconstruction.add_argument("--design", type=Path, required=True)
    reconstruction.add_argument("--output", type=Path, default=Path("artifacts/qmix-reconstruction"))
    health = subcommands.add_parser("qmix-health", help="Run controlled AI-policy health monitoring")
    dual_health = subcommands.add_parser("dual-health", help="Run paired Phase 10A dual-health validation")
    dual_health.add_argument("--experiment", type=Path, default=Path("artifacts/qmix-matra-stability"))
    dual_health.add_argument("--output", type=Path, default=Path("artifacts/dual-health"))
    dual_health.add_argument("--seeds", type=int, nargs="+", default=(7,))
    dual_health.add_argument("--full", action="store_true", help="Run all ten cases per seed")
    health_causal = subcommands.add_parser("health-causal", help="Run paired Phase 10B AI-health evaluation")
    health_causal.add_argument("--experiment", type=Path, default=Path("artifacts/qmix-matra-stability"))
    health_causal.add_argument("--output", type=Path, default=Path("artifacts/health-causal"))
    health_causal.add_argument("--training-seeds", type=int, nargs="+", default=(7, 19, 31))
    health_causal.add_argument("--held-seeds", type=int, nargs="+", default=(41, 53))
    opportunity = subcommands.add_parser("health-opportunity", help="Audit Phase 10B recovery headroom offline")
    opportunity.add_argument("--experiment", type=Path, default=Path("artifacts/qmix-matra-stability"))
    opportunity.add_argument("--source", type=Path,
        default=Path("artifacts/health-causal-phase10b-final-v4/report.json"))
    opportunity.add_argument("--output", type=Path, default=Path("artifacts/health-opportunity"))
    opportunity.add_argument("--branch-limit", type=int, default=10000)
    correlated = subcommands.add_parser("correlated-resilience", help="Run Phase 11A generated-system comparison")
    correlated.add_argument("--output", type=Path, default=Path("artifacts/correlated-resilience"))
    correlated.add_argument("--development-per-cell", type=int, default=1)
    correlated.add_argument("--validation-per-cell", type=int, default=1)
    correlated.add_argument("--held-out-per-cell", type=int, default=2)
    correlated.add_argument("--faults-per-level", type=int, default=3)
    correlated.add_argument("--base-seed", type=int, default=11071)
    correlated.add_argument("--marginal-failure-probability", type=float, default=.18)
    correlated.add_argument("--chord-probability", type=float, default=.12)
    correlated.add_argument("--placement-credits", type=int, default=4)
    correlated.add_argument("--storage-bytes", type=int, default=4096)
    correlated.add_argument("--cpu-cap", type=float, default=.25)
    correlated.add_argument("--energy-cap", type=float, default=2.5)
    gate = subcommands.add_parser("gray-gate", help="Day-1 gray-failure go/no-go gate (development + validation only)")
    gate.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    gate.add_argument("--base-seed", type=int, default=20261127)
    gate.add_argument("--development-per-cell", type=int, default=6)
    gate.add_argument("--validation-per-cell", type=int, default=4)
    gate.add_argument("--sizes", type=int, nargs="+", default=[12, 24, 48])
    gate.add_argument("--retry-detection-delay", type=float, default=.5)
    gate.add_argument("--gray-background-probability", type=float, default=.18)
    gate.add_argument("--no-stochastic", action="store_true", help="Skip the Phase 11A correlated strata")
    gate.add_argument("--bootstrap-replicates", type=int, default=10000)
    seeds = subcommands.add_parser("seed-value", help="Step 0: Recovery Seed value vs redundancy (development + validation only)")
    seeds.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    seeds.add_argument("--base-seed", type=int, default=20261127)
    seeds.add_argument("--development-per-cell", type=int, default=6)
    seeds.add_argument("--validation-per-cell", type=int, default=4)
    seeds.add_argument("--sizes", type=int, nargs="+", default=[12, 24, 48])
    seeds.add_argument("--no-stochastic", action="store_true")
    seeds.add_argument("--bootstrap-replicates", type=int, default=10000)
    learned = subcommands.add_parser("learned-baselines", help="Step 2: QMIX vs MATRA-adapted vs CoHeal-QMIX (development data)")
    learned.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    learned.add_argument("--episodes", type=int, default=1200)
    learned.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31, 43, 59])
    learned.add_argument("--scenario-seed", type=int, default=20261128)
    learned.add_argument("--train-cases", type=int, default=24)
    learned.add_argument("--validation-cases", type=int, default=12)
    learned.add_argument("--evaluation-cases", type=int, default=24)
    learned.add_argument("--validation-interval", type=int, default=100)
    learned.add_argument("--strict-operational", action="store_true",
                         help="Give every arm CoHeal's dependency-derived 'operational' observation field")
    learned.add_argument("--framework", action="store_true",
                         help="(A) Only CoHeal arms get Recovery Seeds; QMIX/MATRA as published have none")
    learned.add_argument("--train-exclude", nargs="*", default=[],
                         help="(B) Failure families hidden from training/validation, e.g. gray_cooperation")
    learned.add_argument("--stale-claim-timeout", type=float, default=0.0,
                         help="(C) Seconds an unanswered command from a non-operational agent holds its locks")
    learned.add_argument("--fault-at-start", action="store_true",
                         help="Fault present at the first decision, so no arm can pre-empt it proactively")
    gdrr = subcommands.add_parser("gdrr-baseline", help="Step 3: GDRR-inspired central controller on a Step 2 run's cases")
    gdrr.add_argument("--reference", type=Path, required=True, help="A finished learned-baselines output, e.g. artifacts/learned-R")
    gdrr.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    c2 = subcommands.add_parser("architecture-c2", help="Step 3b C2: rule-based architecture test on generated systems")
    c2.add_argument("--output", type=Path, required=True, help="Directory; per-system results inside are reused")
    c2.add_argument("--heldout", action="store_true",
                    help="Step 4: fresh base seed from FREEZE.md, Seed placement frozen from --frozen-from")
    c2.add_argument("--frozen-from", type=Path, default=Path("artifacts/step3b-stabilisation/c2"),
                    help="Development C2 output whose placement_policy.json is reused (held-out only)")
    c2s = subcommands.add_parser("c2-sweep", help="Step 3b C2 sensitivity: gap vs Seed detection delay and activation time")
    c2s.add_argument("--output", type=Path, default=Path("artifacts/step3b-stabilisation/c2-sweep"))
    c2c = subcommands.add_parser("c2-sweep-compare", help="Step 3b Deviation 5: compare the sweep rerun with its first run")
    c2c.add_argument("--output", type=Path, default=Path("artifacts/step3b-stabilisation/c2-sweep"))
    c2c.add_argument("--previous", type=Path, required=True, help="Folder with the first run's cells")
    s3b = subcommands.add_parser("step3b-train", help="Step 3b: resumable training units (one result per arm/config/seed)")
    s3b.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    s3b.add_argument("--suite", choices=("base", "c1", "d"), required=True)
    s3b.add_argument("--setting", choices=("R", "A", "B", "C2"), required=True)
    s3b.add_argument("--arms", nargs="+", required=True)
    s3b.add_argument("--configs", nargs="+", default=["chosen"],
                     help="Config names (Q0-Q3 / P0-P3) or 'chosen' (from stage1_choice.json)")
    s3b.add_argument("--seeds", type=int, nargs="+", required=True)
    s3b.add_argument("--episodes", type=int, default=1200,
                     help="Matched budget is 1200. Any other value is the disclosed GDRR sensitivity only and "
                          "must use a separate --root")
    s3bx = subcommands.add_parser("step3b-sensitivity", help="Step 3b: report GDRR P2 x2-episodes vs P2/P0 x1")
    s3bx.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    s3bx.add_argument("--sensitivity-root", type=Path,
                      default=Path("artifacts/step3b-stabilisation/sensitivity-gdrr-p2-2x"))
    s3b1 =subcommands.add_parser("step3b-stage1", help="Step 3b: choose configs from Stage-1 validation curves")
    s3b1.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    s3bs = subcommands.add_parser("step3b-summary", help="Step 3b: report one suite/setting with the chosen configs")
    s3bs.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    s3bs.add_argument("--suite", choices=("base", "c1", "d", "base_h", "c1_h", "d_h"), required=True)
    s3bh = subcommands.add_parser("step3b-heldout",
                                  help="Step 4: evaluate frozen checkpoints once on a held-out suite (FREEZE.md)")
    s3bh.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    s3bh.add_argument("--suite", choices=("base_h", "c1_h", "d_h"), required=True)
    s3bh.add_argument("--setting", choices=("R", "A", "B", "C2"), required=True)
    s3bh.add_argument("--arms", nargs="+", required=True)
    s3bh.add_argument("--seeds", type=int, nargs="+", required=True)
    aih = subcommands.add_parser("ai-health", help="AI-health experiment (PLAN-AIH-XAI.md section 1), run once")
    aih.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    aih.add_argument("--output", type=Path, default=Path("artifacts/step3b-stabilisation/ai-health"))
    spl = subcommands.add_parser("seed-placement", help="Experiment P: Seed placement (PLAN-PLACEMENT.md)")
    spl.add_argument("--split", choices=("development", "held_out"), required=True)
    spl.add_argument("--systems-per-cell", type=int, default=5)
    spl.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    xai = subcommands.add_parser("explainability", help="Explainability experiment (PLAN-AIH-XAI.md section 2), run once")
    xai.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    xai.add_argument("--output", type=Path, default=Path("artifacts/step3b-stabilisation/explainability"))
    s3bs.add_argument("--setting", choices=("R", "A", "B", "C2"), required=True)
    s3bs.add_argument("--seeds", type=int, nargs="+", required=True)
    s3bs.add_argument("--name", required=True, help="Report file stem, e.g. base-R-all8")
    s3bs.add_argument("--ablations", action="store_true",
                      help="Report COHEAL_QMIX against its ablations (and MATRA_ADAPTED) instead of the main arms")
    s3bt = subcommands.add_parser("step3b-timing", help="Step 3b: record first-unit wall time, print projected total")
    s3bt.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    s3bt.add_argument("--stage", choices=("c2", "stage1_first_seed", "stage2_first_seed", "c1_first_seed"))
    s3bt.add_argument("--seconds", type=float)
    s3bs.add_argument("--note", default="", help="Text added to the top of the report (e.g. a seed reduction)")
    s3bp = subcommands.add_parser("step3b-preflight", help="Step 3b C1: GDRR_PROTECTED_TL vs GDRR_IMMORTAL equivalence")
    s3bp.add_argument("--root", type=Path, default=Path("artifacts/step3b-stabilisation"))
    breakeven = subcommands.add_parser("break-even", help="Break-even: extra active agent vs Seed (Eqs. 46-48)")
    breakeven.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    breakeven.add_argument("--seed-value", type=Path, default=Path("artifacts/seed-value-step0"))
    breakeven.add_argument("--cost-profile", type=Path, default=Path("artifacts/cost-profile-laptop"))
    costs = subcommands.add_parser("cost-profile", help="MEASURED laptop cost: extra active agent vs dormant Seed")
    costs.add_argument("--output", type=Path, required=True, help="Fresh directory; must not exist")
    costs.add_argument("--experiment", type=Path, default=Path("artifacts/qmix-matra-stability"))
    costs.add_argument("--repetitions", type=int, default=5)
    costs.add_argument("--seconds", type=float, default=3.0, help="Timing window per process")
    reachability = subcommands.add_parser("correlated-reachability", help="Audit bounded recovery search on a Phase 11A manifest")
    reachability.add_argument("experiment", type=Path)
    health.add_argument("--experiment", type=Path, required=True)
    health.add_argument("--output", type=Path, default=Path("artifacts/qmix-health"))
    diagnostics.add_argument("--output", type=Path, default=Path("artifacts/qmix-diagnostics"))
    diagnostics.add_argument("--episodes", type=int, default=256)
    diagnostics.add_argument("--seeds", type=int, nargs="+", default=(7, 19))
    diagnostics.add_argument("--interval", type=int, default=64)
    diagnostics.add_argument("--imitation-updates", type=int, default=0)
    diagnostics.add_argument("--held-design", type=Path)
    diagnostics.add_argument("--held-episodes", type=int, default=96)
    validation.add_argument("--output", type=Path, default=Path("artifacts/qmix-validation"))
    validation.add_argument("--episodes", type=int, default=72)
    validation.add_argument("--seeds", type=int, nargs="+", default=(7, 19, 31))
    validation.add_argument("--scenario-seed", type=int, default=23)
    validation.add_argument("--evaluation-seed", type=int, default=101)
    validation.add_argument("--diversity", type=int, default=6)
    validation.add_argument("--validation-interval", type=int, default=16)
    validation.add_argument("--reward-weights", type=json.loads, default={})
    validation.add_argument("--outage-weight", type=float, default=0.5)
    validation.add_argument("--outage-weights", type=float, nargs="+")
    validation.add_argument("--benchmark", action="store_true")
    validation.add_argument("--observation-ablation", action="store_true")
    validation.add_argument("--message-delay", type=float, default=1)
    validation.add_argument("--message-expiry", type=float, default=3)
    validation.add_argument("--message-bytes", type=int, default=12)
    validation.add_argument("--message-drop-every", type=int, default=0)
    validation.add_argument("--updates-per-episode", type=int, default=1)
    training.add_argument("--outage-weight", type=float, default=0)
    training.add_argument("--updates-per-episode", type=int, default=1)
    for name in ("batch_size", "replay_size", "agent_hidden", "mixer_hidden", "hyper_hidden",
                 "target_interval", "epsilon_episodes"):
        for parser_for_config in (training, validation):
            parser_for_config.add_argument("--" + name.replace("_", "-"), type=int)
    for name in ("learning_rate", "gamma", "gradient_clip", "epsilon_start", "epsilon_end",
                 "reference_interval"):
        for parser_for_config in (training, validation):
            parser_for_config.add_argument("--" + name.replace("_", "-"), type=float)
    training.add_argument("--previous-action", action=argparse.BooleanOptionalAction, default=None)
    validation.add_argument("--previous-action", action=argparse.BooleanOptionalAction, default=None)
    evaluation = subcommands.add_parser("qmix-eval", help="Evaluate a saved QMIX policy and both validators")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--seed", type=int, default=101)
    evaluation.add_argument("--output", type=Path)
    evaluation.add_argument("--design", type=Path, help="Evaluate the frozen suite from this design file")
    evaluation.add_argument("--split", choices=("validation", "held_out"), default="held_out")
    args = parser.parse_args()
    if args.command == "correlated-reachability":
        from coheal.scenarios.correlated_resilience import GeneratorSpec, audit_recovery_search
        spec = GeneratorSpec(**json.loads((args.experiment / "generator_spec.json").read_text(encoding="utf-8")))
        result = audit_recovery_search(spec)
        target = args.experiment / "reachability_audit.json"
        target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"audit": str(target), "counts": result["counts"]}, indent=2))
        return
    if args.command == "gray-gate":
        from coheal.scenarios.gray_failure_gate import (GateSpec, _progress,
            run_gray_gate, save_gray_gate)
        if args.output.exists():
            parser.error(f"--output {args.output} already exists; use a fresh directory")
        spec = GateSpec(base_seed=args.base_seed, sizes=tuple(args.sizes),
            development_per_cell=args.development_per_cell,
            validation_per_cell=args.validation_per_cell,
            retry_detection_delay=args.retry_detection_delay,
            gray_background_probability=args.gray_background_probability,
            include_stochastic=not args.no_stochastic,
            bootstrap_replicates=args.bootstrap_replicates)
        result = run_gray_gate(spec, progress=_progress)
        save_gray_gate(result, args.output)
        gate_result = result["summary"]["gate"]
        print(json.dumps({"gate": gate_result["decision"],
                          "mean_difference": gate_result["result"]["mean_difference"]
                          if gate_result["result"] else None,
                          "ci95": gate_result["result"]["ci95"] if gate_result["result"] else None,
                          "report": str(args.output / "report.md"),
                          "rows": len(result["rows"]),
                          "excluded_systems": len(result["excluded_systems"])}, indent=2))
        return
    if args.command == "learned-baselines":
        from coheal.scenarios.learned_baselines import (BaselineSpec, run_learned_baselines,
                                                        save_learned_baselines)
        from coheal.scenarios.seed_value import _progress
        if args.output.exists():
            parser.error(f"--output {args.output} already exists; use a fresh directory")
        spec = BaselineSpec(scenario_seed=args.scenario_seed, train_cases=args.train_cases,
                            validation_cases=args.validation_cases, evaluation_cases=args.evaluation_cases,
                            episodes=args.episodes, seeds=tuple(args.seeds),
                            validation_interval=args.validation_interval,
                            strict_operational=args.strict_operational, framework=args.framework,
                            train_exclude=tuple(args.train_exclude),
                            stale_claim_timeout=args.stale_claim_timeout,
                            fault_at_start=args.fault_at_start)
        result = run_learned_baselines(spec, args.output, progress=_progress)
        save_learned_baselines(result, args.output)
        groups = result["summary"]["groups"]
        print(json.dumps({"report": str(args.output / "report.md"), "mission_loss": {
            group: {arm: round(value["mission_loss"]["mean"], 3) for arm, value in groups[group]["arms"].items()}
            for group in ("recoverable", "gray_assigned_role") if group in groups}}, indent=2))
        return
    if args.command == "architecture-c2":
        from coheal.scenarios.architecture_c2 import (HELDOUT_BASE_SEED, C2Spec, run_architecture_c2,
                                                      save_architecture_c2)
        from coheal.scenarios.seed_value import _progress
        if args.heldout:
            if args.output.resolve() == args.frozen_from.resolve():
                parser.error("--heldout must write to a separate --output")
            policy = json.loads((args.frozen_from / "placement_policy.json").read_text(encoding="utf-8"))
            result = run_architecture_c2(C2Spec(base_seed=HELDOUT_BASE_SEED), args.output, progress=_progress,
                                         frozen_policy=policy)
        else:
            result = run_architecture_c2(C2Spec(), args.output, progress=_progress)
        save_architecture_c2(result, args.output)
        arms = result["summary"]["arms"]
        print(json.dumps({"report": str(args.output / "report.md"), "mission_loss": {
            key: {arm: round(value["mission_loss_mean"], 3) for arm, value in arms[key].items()}
            for key in ("R1_lost|all", "R2_lost|all", "both_lost|all") if key in arms}}, indent=2))
        return
    if args.command == "step3b-timing":
        from coheal.scenarios import stabilisation as st
        if (args.stage is None) != (args.seconds is None):
            parser.error("--stage and --seconds go together")
        timing_path = args.root / "timing.json"
        result = (st.record_timing(args.root, args.stage, args.seconds) if args.stage else
                  st.projection(json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}))
        print(json.dumps(result))
        return
    if args.command == "c2-sweep-compare":
        from coheal.scenarios.c2_sensitivity import compare_runs, render_comparison
        result = compare_runs(args.output / "cells", args.previous)
        (args.output / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        (args.output / "comparison.md").write_text(render_comparison(result), encoding="utf-8")
        print(json.dumps({"default_cell_unchanged": result["default_cell_unchanged"],
                          "changed_groups": len(result["changed"])}))
        return
    if args.command == "c2-sweep":
        from coheal.scenarios.c2_sensitivity import SweepSpec, run_sweep, save_sweep
        from coheal.scenarios.seed_value import _progress
        report = run_sweep(SweepSpec(), args.output, progress=_progress)
        save_sweep(report, args.output)
        print(json.dumps({"report": str(args.output / "report.md"), "cells": len(report["summary"]) // 3}))
        return
    if args.command == "step3b-sensitivity":
        from coheal.scenarios import gdrr_sensitivity as gs
        report = gs.compare(args.root, args.sensitivity_root)
        (args.sensitivity_root / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (args.sensitivity_root / "report.md").write_text(gs.render(report), encoding="utf-8")
        print(json.dumps({arm: {name: {"score": r["score"], "collapses": r["collapses"],
                                       "fixed_policy_seeds": r["fixed_policy_seeds"]} for name, r in rows.items()}
                          for arm, rows in report["arms"].items()}, indent=2))
        return
    if args.command == "ai-health":
        from coheal.scenarios import ai_health as ah
        from coheal.scenarios.seed_value import _progress
        if (args.output / "report.json").exists():
            parser.error("AI-health output exists; the experiment is run once")
        wo = ah.run_wo(args.root, progress=_progress)
        shift = ah.run_shift(args.root, progress=_progress)
        report = ah.summarize(wo, shift)
        ah.save(report, wo, shift, args.output)
        print(json.dumps({"report": str(args.output / "report.md")}))
        return
    if args.command == "seed-placement":
        from coheal.scenarios import seed_placement as sp
        if args.output.exists():
            parser.error("Output exists; each placement run writes a fresh directory")
        if args.split == "held_out":
            freeze = Path("artifacts/seed-placement/FREEZE-P.json")
            if not freeze.exists():
                parser.error("Held-out placement requires artifacts/seed-placement/FREEZE-P.json (freeze first)")
            if args.systems_per_cell != 5:
                parser.error("Held-out placement uses the pre-declared 5 systems per cell")
        spec = sp.PSpec(systems_per_cell=args.systems_per_cell, split=args.split,
                        base_seed=sp.HELDOUT_BASE_SEED if args.split == "held_out" else sp.DEVELOPMENT_BASE_SEED)
        report = sp.run(spec, progress=lambda sid: print(sid, flush=True), workers=6)
        sp.save(report, args.output)
        print(json.dumps({"report": str(args.output / "report.md")}))
        return
    if args.command == "explainability":
        from coheal.scenarios import explainability as xa
        from coheal.scenarios.seed_value import _progress
        if (args.output / "summary.json").exists():
            parser.error("Explainability output exists; the experiment is run once")
        out = xa.run(args.root, progress=_progress)
        xa.save(out, args.output)
        print(json.dumps({"report": str(args.output / "report.md")}))
        return
    if args.command == "step3b-heldout":
        from coheal.scenarios import stabilisation as st
        from coheal.scenarios.seed_value import _progress
        choice = json.loads((args.root / "stage1_choice.json").read_text(encoding="utf-8"))
        arms = {arm: st.chosen_config(choice, arm) for arm in args.arms}
        st.evaluate_heldout(args.root, args.suite, args.setting, arms, args.seeds, progress=_progress)
        return
    if args.command in ("step3b-train", "step3b-stage1", "step3b-summary", "step3b-preflight"):
        from coheal.scenarios import stabilisation as st
        from coheal.scenarios.seed_value import _progress
        choice_path = args.root / "stage1_choice.json"
        if args.command == "step3b-preflight":
            result = st.placement_equivalence()
            (args.root / "c1_preflight.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
            print(json.dumps({"identical": result["identical"], "n_differences": result["n_differences"],
                              "decision": "drop GDRR_PROTECTED_TL" if result["identical"] else "keep both"}))
            return
        if args.command == "step3b-stage1":
            choice = st.stage1_choose(args.root)
            choice["code_sha256"] = st.code_hashes()
            choice_path.write_text(json.dumps(choice, indent=2), encoding="utf-8")
            (args.root / "stage1_report.md").write_text(st.render_stage1(choice), encoding="utf-8")
            print(json.dumps({arm: {"chosen": value["chosen"], "reason": value["reason"]}
                              for arm, value in choice["arms"].items()}, indent=2))
            return
        if args.command == "step3b-train":
            if args.episodes != 1200 and args.root.resolve() == Path("artifacts/step3b-stabilisation").resolve():
                parser.error("--episodes other than 1200 must write to a separate --root (sensitivity only)")
            for arm in args.arms:
                if args.configs == ["chosen"]:
                    chosen = st.chosen_config(json.loads(choice_path.read_text(encoding="utf-8")), arm)
                    if chosen is None:
                        parser.error(f"Stage 1 has no complete choice for {arm}")
                    configs = [chosen]
                else:
                    configs = args.configs
                st.run_units(args.root, args.suite, args.setting, [arm], configs, args.seeds, progress=_progress,
                             episodes=args.episodes)
            return
        choice = json.loads(choice_path.read_text(encoding="utf-8"))
        d_suite = st.parent_suite(args.suite) == "d"
        if args.ablations or d_suite:
            arms = st.D_ARMS if d_suite else (st.ABLATION_SOURCE, *st.ABLATIONS, "MATRA_ADAPTED")
            choice = {"arms": {arm: {"chosen": st.chosen_config(choice, arm)} for arm in arms}}
        report = st.summarize_setting(args.root, args.suite, args.setting, choice, tuple(args.seeds))
        out = args.root / "reports"
        out.mkdir(parents=True, exist_ok=True)
        data = "HELD-OUT" if args.suite in st.HELDOUT else "development data"
        (out / f"{args.name}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        (out / f"{args.name}.md").write_text(st.render(report, f"Step 3b {args.name} (SYNTHETIC; {data})", args.note),
                                             encoding="utf-8")
        print(json.dumps({"report": str(out / f"{args.name}.md"),
                          "collapses": {arm: v["collapse_count"] for arm, v in report["arms"].items()},
                          "rule_level": report["rule_level"],
                          "seeds_within_rule_level_validation": {
                              arm: f"{v['worst_family']['validation_selected_checkpoint']['within']}/"
                                   f"{v['worst_family']['validation_selected_checkpoint']['n']}"
                              for arm, v in report["arms"].items()}}, indent=2))
        return
    if args.command == "gdrr-baseline":
        from coheal.scenarios.gdrr_baseline import run_gdrr_baseline, save_gdrr_baseline
        from coheal.scenarios.seed_value import _progress
        if args.output.exists():
            parser.error(f"--output {args.output} already exists; use a fresh directory")
        result = run_gdrr_baseline(args.reference, args.output, progress=_progress)
        save_gdrr_baseline(result, args.output)
        groups = result["summary"]["groups"]
        print(json.dumps({"report": str(args.output / "report.md"), "mission_loss": {
            group: {arm: round(value["mission_loss"]["mean"], 3) for arm, value in groups[group]["arms"].items()}
            for group in ("all", "family=gray_cooperation", "family=seed_coordination") if group in groups}}, indent=2))
        return
    if args.command == "break-even":
        from coheal.scenarios.break_even import BreakEvenInputs, run_break_even, save_break_even
        if args.output.exists():
            parser.error(f"--output {args.output} already exists; use a fresh directory")
        result = run_break_even(BreakEvenInputs(args.seed_value, args.cost_profile))
        save_break_even(result, args.output)
        print(json.dumps({"report": str(args.output / "report.md")}, indent=2))
        return
    if args.command == "cost-profile":
        from coheal.scenarios.cost_profile import run_cost_profile, save_cost_profile
        from coheal.scenarios.seed_value import _progress
        if args.output.exists():
            parser.error(f"--output {args.output} already exists; use a fresh directory")
        args.output.mkdir(parents=True)
        result = run_cost_profile(args.experiment, args.output, repetitions=args.repetitions,
                                  seconds=args.seconds, progress=_progress)
        save_cost_profile(result, args.output)
        cpu, memory = result["cpu"], result["memory"]
        print(json.dumps({"report": str(args.output / "report.md"),
            "active_ms_per_decision": round(cpu["active_seconds_per_decision"]["mean"] * 1e3, 4),
            "seed_us_per_tick": round(cpu["seed_seconds_per_tick"]["mean"] * 1e6, 3),
            "cpu_ratio_active_over_seed": round(cpu["ratio_active_over_seed"], 1),
            "active_MB_above_bare": round(memory["active_above_bare_bytes"] / 1_048_576, 1),
            "seed_MB_above_bare": round(memory["seed_above_bare_bytes"] / 1_048_576, 1),
            "activation_total_s": round(result["activation"]["total_seconds"]["mean"], 3)}, indent=2))
        return
    if args.command == "seed-value":
        from coheal.scenarios.seed_value import (SeedSpec, _progress, run_seed_value,
                                                  save_seed_value)
        if args.output.exists():
            parser.error(f"--output {args.output} already exists; use a fresh directory")
        spec = SeedSpec(base_seed=args.base_seed, sizes=tuple(args.sizes),
                        development_per_cell=args.development_per_cell,
                        validation_per_cell=args.validation_per_cell,
                        include_stochastic=not args.no_stochastic,
                        bootstrap_replicates=args.bootstrap_replicates)
        result = run_seed_value(spec, progress=_progress)
        save_seed_value(result, args.output)
        arms = result["summary"]["arms"].get("plane_loss|pooled", {})
        print(json.dumps({"report": str(args.output / "report.md"), "rows": len(result["rows"]),
                          "plane_loss_restored": {arm: f"{value['restored']}/{value['fault_rows']}"
                                                  for arm, value in arms.items()},
                          "excluded_systems": len(result["excluded_systems"])}, indent=2))
        return
    if args.command == "correlated-resilience":
        from coheal.scenarios.correlated_resilience import (GeneratorSpec,
            run_correlated_resilience, save_correlated_resilience)
        spec = GeneratorSpec(development_per_cell=args.development_per_cell,
            validation_per_cell=args.validation_per_cell,
            held_out_per_cell=args.held_out_per_cell,
            faults_per_level=args.faults_per_level, base_seed=args.base_seed,
            marginal_failure_probability=args.marginal_failure_probability,
            chord_probability=args.chord_probability,
            placement_credits=args.placement_credits, storage_bytes=args.storage_bytes,
            cpu_cap=args.cpu_cap, energy_cap=args.energy_cap)
        result = run_correlated_resilience(spec)
        save_correlated_resilience(result, args.output)
        print(json.dumps({"summary": str(args.output / "summary.json"),
                          "results": str(args.output / "results.jsonl"),
                          "systems": len(result["systems"]), "rows": len(result["rows"])}, indent=2))
        return
    if args.command == "health-opportunity":
        from coheal.scenarios.health_opportunity_audit import audit, save_audit
        result = audit(args.experiment, args.source, branch_limit=args.branch_limit)
        save_audit(result, args.output)
        print(json.dumps({"audit": str(args.output / "audit.json"),
                          "summary": result["summary"]}, indent=2))
        return
    if args.command == "health-causal":
        from coheal.scenarios.health_causal_experiment import run_health_causal, save_health_causal
        result = run_health_causal(args.experiment, training_seeds=tuple(args.training_seeds),
                                   held_seeds=tuple(args.held_seeds))
        save_health_causal(result, args.output)
        print(json.dumps({"report": str(args.output / "report.json"),
                          "text": str(args.output / "report.txt"),
                          "episodes": len(result["episodes"])}, indent=2))
        return
    if args.command == "dual-health":
        from coheal.scenarios.dual_health_experiment import run_dual_health, save_dual_health
        result = run_dual_health(args.experiment, seeds=tuple(args.seeds), smoke=not args.full)
        save_dual_health(result, args.output)
        print(json.dumps({"report": str(args.output / "report.json"),
                          "text": str(args.output / "report.txt"),
                          "episodes": len(result["episodes"])}, indent=2))
        return
    if args.command == "mar-f":
        from coheal.scenarios.mar_f_demo import run_mar_f, save_mar_f
        result = run_mar_f(args.experiment)
        save_mar_f(result, args.output)
        print(json.dumps({"report": str(args.output / "report.json"),
                          "text": str(args.output / "report.txt"),
                          "same_host_parity": result["same_host_seed_cold_outcome_parity"],
                          "profile_bytes": result["resource_profile"]["serialized_policy_bytes"]}, indent=2))
        return
    if args.command == "mar-search":
        from coheal.scenarios.mar_search import run_mar_search, save_mar_search
        report = run_mar_search(seeds=tuple(args.seeds), sample_count=args.sample_count)
        summary = save_mar_search(report, args.output)
        print(json.dumps({"report": str(args.output / "report.json"),
                          "rows": len(report["rows"]), "summary": summary["counts"]}, indent=2))
        return
    if args.command == "architecture-compare":
        from coheal.scenarios.architecture_demo import run_architecture_comparison
        result = run_architecture_comparison(random_seed=args.seed)
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(result["label"])
            for row in result["budgets"]:
                print(f"Budget {row['budget']}")
                for name, arm in row["architectures"].items():
                    if not arm["feasible"]:
                        print(f"  {name}: infeasible; nearest={arm['nearest_feasible']}")
                        continue
                    print(f"  {name}: placement={arm['placement']} cost={arm['cost']} "
                          f"loss={arm['mission_loss_sum']} design={arm['design_coverage']} "
                          f"held={arm['held_out_coverage']} dominated_by={arm['pareto_dominated_by']}")
                    for fault, case in arm["cases"].items():
                        print(f"    {fault}: actionable={case['actionable']} "
                              f"restored={case['mission_restored']} loss={case['mission_loss']} "
                              f"delay={case['capped_delay']} unresolved={case['unresolved_tasks']}")
        return
    if args.command == "mar-compare":
        from coheal.scenarios.mar_demo import run_mar_demo
        result = run_mar_demo(args.seed)
        if args.json:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            print(result["label"])
            for name, architecture in result["architectures"].items():
                print(f"{name}: {architecture['active_roles']} roles; placement={architecture['placement']}; "
                      f"cost={architecture['cost']}; design={architecture['design_coverage']}; "
                      f"held-out={architecture['held_out_coverage']}")
                for fault, case in architecture["cases"].items():
                    print(f"  {fault}: restored={case['mission_restored']} loss={case['mission_loss']} "
                          f"time={case['recovery_time']} actions={case['selected_actions']}")
        return
    if args.command == "qmix-health":
        from coheal.scenarios.policy_health_demo import run_health_demo
        result = run_health_demo(args.experiment, args.output)
        print(json.dumps({"report": str(args.output / "report.json"),
                          "trace": str(args.output / "trace.txt"),
                          "summary": result["summary"],
                          "runtime_seconds": result["runtime_seconds"]}, indent=2))
        return
    if args.command == "qmix-reconstruct":
        from coheal.scenarios.policy_reconstruction_demo import run_reconstruction_demo
        result = run_reconstruction_demo(args.experiment, args.design, args.output)
        print(json.dumps({"report": str(args.output / "report.json"), "runtime_seconds": result["runtime_seconds"],
                          "cases": {name: {
                              "loaded": any(event["kind"] == "policy_bootstrap" and event["loaded"]
                                            for event in case["events"]),
                              "mission_loss": case["mission_loss"],
                              "restoration_times": case["restoration_times"],
                          } for name, case in result["cases"].items()}}, indent=2))
        return
    if args.command == "qmix-stability":
        from coheal.learning.qmix_stability import run_stability
        result = run_stability(args.output, args.design, args.episodes, args.ablation_episodes)
        print(json.dumps({"summary": str(args.output / "summary.json"),
                          "runtime_seconds": result["runtime_seconds"]}, indent=2))
        return
    if args.command == "qmix-diagnose":
        try:
            from coheal.learning.qmix_diagnostics import run_diagnostics
        except ModuleNotFoundError as error:
            if error.name == "torch":
                parser.error('QMIX requires PyTorch. Install the optional extra with pip install -e ".[qmix]".')
            raise
        result = run_diagnostics(args.output, args.episodes, tuple(args.seeds), args.interval,
                                 args.imitation_updates, args.held_design, args.held_episodes)
        print(json.dumps({key: value for key, value in result.items() if key != "representation"},
                         indent=2, allow_nan=False))
        return
    if args.command in ("qmix-train", "qmix-eval", "qmix-validate"):
        try:
            from coheal.learning.qmix_runner import QMIXConfig, evaluate, train
        except ModuleNotFoundError as error:
            if error.name == "torch":
                parser.error('QMIX requires PyTorch. Install the optional extra with pip install -e ".[qmix]".')
            raise
        if args.command != "qmix-eval":
            settings = {name: getattr(args, name) for name in vars(QMIXConfig())
                        if getattr(args, name) is not None}
            from coheal.learning.environment import RewardWeights
            if args.command == "qmix-train":
                result = train(args.output, args.episodes, args.seed, QMIXConfig(**settings),
                               weights=RewardWeights(outage=args.outage_weight),
                               updates_per_episode=args.updates_per_episode)
            else:
                from coheal.learning.qmix_validation import run_validation
                from coheal.learning.resource_observation import AdvertisementSettings
                weights = RewardWeights(**{**args.reward_weights, "outage": args.outage_weight})
                report = run_validation(
                    args.output, seeds=tuple(args.seeds), episodes=args.episodes,
                    diversity=args.diversity, scenario_seed=args.scenario_seed,
                    config=QMIXConfig(**settings), reference_weights=weights,
                    updates_per_episode=args.updates_per_episode,
                    validation_interval=args.validation_interval, evaluation_seed=args.evaluation_seed,
                    outage_weights=tuple(args.outage_weights) if args.outage_weights is not None else None,
                    benchmark=args.benchmark or args.observation_ablation,
                    observation_ablation=AdvertisementSettings(
                        args.message_delay, args.message_expiry, args.message_bytes, args.message_drop_every,
                    ) if args.observation_ablation else None,
                )
                result = {"summary": str(args.output / "summary.json"),
                          "runtime_seconds": report["runtime_seconds"],
                          "aggregate": report["aggregate"]}
        else:
            if args.design is None:
                result = evaluate(args.checkpoint, args.seed)
            else:
                from coheal.learning.environment import RewardWeights
                from coheal.scenarios.qmix_scenarios import Scenario
                design = json.loads(args.design.read_text(encoding="utf-8"))
                cases = tuple(Scenario.from_record(row) for row in design["suites"][args.split])
                result = evaluate(args.checkpoint, args.seed, scenarios=cases,
                                  weights=RewardWeights(**design["reference_reward"]))
        rendered = json.dumps(result, indent=2, allow_nan=False)
        if args.command == "qmix-eval" and args.output is not None:
            args.output.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return
    if args.command == "rl-demo":
        episodes = run_learning_demo(seed=args.seed)
        if args.json:
            print(json.dumps(episodes, indent=2))
        else:
            print(episodes["label"])
            print(f"Roles: {episodes['roles']}; actions: {episodes['action_space']}")
            for name, episode in episodes["episodes"].items():
                print(f"{name}: mission loss={episode['mission_loss']} s; "
                      f"final instances={episode['final_instances']}")
                for row in episode["trajectory"]:
                    print(f"  t={row['time']} M={row['mission_availability']} "
                          f"reward={row['reward']:.3f} actions={row['actions']}")
                for event in episode["events"]:
                    print(f"  t={event['time']} {event['kind']} {event['action']}")
        return
    if args.command == "compare":
        comparison = run_comparison(random_seed=args.random_seed, suspicion_delay=args.suspicion_delay)
        if args.json:
            print(json.dumps(comparison, indent=2))
        else:
            print(comparison["label"])
            print("Architecture | Scenario | Coverage | Activation | Actionable s | Full s | Loss s")
            for name, plan in comparison["architectures"].items():
                print(f"{name} deployed={plan['selected']} credits={plan['placement_cost']} "
                      f"standby={plan['standby']} sync_bytes={plan['standby_synchronization_bytes']}")
                for scenario, report in plan["cases"].items():
                    timeline = report["timeline"]
                    coverage = report["actionable_replacement_coverage"]
                    activation = ",".join(report["activation_successes"]) or "none"
                    print(f"  {name} | {scenario} | {coverage if coverage is not None else 'n/a'} | "
                          f"{activation} | {timeline['time_to_actionable_role']} | "
                          f"{timeline['time_to_full_mission']} | {timeline['cumulative_mission_loss']}")
                    trajectory = ", ".join(f"{point['time']}:{point['mission_availability']}"
                                           for point in timeline["samples"])
                    print(f"    M(t)={trajectory} runtime={timeline['runtime']} "
                          f"unresolved={timeline['unresolved_services']}")
            print("Budget sensitivity (credits, placement cost, sum of scenario loss seconds)")
            for row in comparison["sensitivity"]:
                print(f"  {row['architecture']} | {row['budget']['placement']} | "
                      f"{row['placement_cost']} | {row['total_mission_loss']}")
        return
    if args.command == "demo":
        result = run_demo()
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print("CoHeal v0.1 — OFFLINE feasibility demo (NOT an experiment)")
            for name, status in result["availability"].items():
                print(f"{name}: R1 operational = {status['R1']}, S5 operational = {status['S5']}")
            for name, recovery in result["relay_recovery"].items():
                print(f"{name}: relay task feasible = {recovery['task_feasible']}, "
                      f"R1 assignment infeasible = {recovery['assignment_infeasible']}")
            for key in ("D3_down_seed_D5_with_EXPLICIT_simulated_authority",
                        "D3_down_seed_D5_without_authority", "D3_and_D5_down", "replacement_host_down"):
                print(f"{key}: actionable = {result[key]['actionable_reconstruction_ARS_candidate']}")
            for name, case in result["recovery_sequences"].items():
                reasons = ", ".join(case["reasons"])
                print(f"{name}: {case['status']} ({case['explored_states']} explored, {reasons})")
                for event in case["attempts"] + case["witness"]:
                    detail = ", ".join(blocker["code"] for blocker in event["blockers"])
                    print(f"  {event['action_id']}: {detail or event['reason']}")
                    state = event["resulting_state"]
                    roles = ", ".join(f"{role}={instance['id']}@{instance['host']}"
                                      for role, instance in state["instances"].items())
                    providers = ", ".join(f"{service['provider']} up={service['up']}"
                                          for service in state["services"].values())
                    print(f"    {roles}; service provider {providers}")
                final = ", ".join(f"{task} up={service['up']}"
                                  for task, service in case["final_state"]["services"].items())
                print(f"  Final service: {final}")
            placement = result["seed_placement"]
            print("Seed placement over the finite five-UAV failure family")
            for seed, row in placement["matrix"].items():
                print(f"  {seed}: " + ", ".join(f"{scenario}={value}" for scenario, value in row.items()))
            for name in ("exact", "greedy", "cheapest_single", "expanded_exact"):
                plan = placement[name]
                print(f"  {name}: selected={plan['selected']}, cost={plan['total_cost']}, "
                      f"uncovered={plan['uncovered']}")
            for scenario, report in placement["scenarios"].items():
                print(f"  {scenario}: {report['classification']}")
                for pair in report["host_pairs"]:
                    blockers = {blocker["code"] for blocker in pair["bootstrap_blockers"]}
                    blockers.update(blocker["code"] for action in pair["critical_actions"]
                                    for blocker in action["blockers"])
                    details = "" if pair["actionable"] else ", ".join(sorted(blockers))
                    print(f"    {pair['seed_id']} -> {pair['host']}: "
                          f"B={pair['bootstrap_feasible']} A={pair['actionable']} "
                          f"{details or pair['reason']}")
            timeline = result["mission_timeline"]
            print(timeline["label"])
            print(timeline["counterfactual"])
            for name, case in timeline["cases"].items():
                print(f"  {name}: loss={case['cumulative_mission_loss']} s, "
                      f"actionable={case['time_to_actionable_role']}, full={case['time_to_full_mission']}")
                for event in case["events"]:
                    blockers = ", ".join(item["code"] for item in event["blockers"])
                    print(f"    t={event['time']} s {event['kind']} {event['subject']} "
                          f"{event['outcome']} {blockers} {event['service_changes']}")
                for point in case["samples"]:
                    print(f"    t={point['time']} s M={point['mission_availability']} {point['services']}")
                print(f"    standby={case['standby']} runtime={case['runtime']}")
            print("Authority is injected test data; no safe failover protocol is implemented.")


if __name__ == "__main__":
    main()
