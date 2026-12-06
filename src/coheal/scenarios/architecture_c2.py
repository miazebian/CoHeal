"""Step 3b C2: rule-based architecture test on generated 12/24/48-UAV systems.

SYNTHETIC; DEVELOPMENT + VALIDATION systems of the Day-1 gate (base seed
20261127). This is a RULE-BASED test of the ARCHITECTURE, not trained GDRR.

Every arm makes the same dependency-checked choices from the same delivered
per-role views (``_script(mode="dependency")``) and gets the same frozen Seed
placement (Step 0 standby ranking). Only who issues the commands differs:

  COHEAL_SEED            decentralised: every recovery role acts on its own view.
  GDRR_RULE_ON_R1        one central controller co-hosted with R1. It is alive only
                         while R1's host and its host-local functions (compute,
                         energy) work; it drops commands for roles its host cannot
                         reach; after the Seed rebuilds R1 it runs on the rebuilt
                         R1 and re-plans every task not already commanded.
  GDRR_RULE_PROTECTED_TL    the same central controller on a node outside every
                         fault of that system (EXTRA ASSUMPTION: a protected node;
                         TOPOLOGY-LIMITED: it can only command roles it can reach).
  COHEAL_TWO / GDRR_RULE_ON_R1_NOSEED   secondary: the same without a Seed.

Controller-to-actor command bytes are not added (favours the central arms).
Sampling unit: generated system; faults are paired repeated measures.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from coheal.core.dependencies import operationally_available
from coheal.scenarios.correlated_resilience import (FAILURE_TIME, _script, evaluate_case, fit_placement_policy,
                                                    generate_system)
from coheal.scenarios.gray_failure_gate import (GateSpec, _bootstrap, _fmt, gate_manifest, paired)
from coheal.scenarios.seed_value import _disable, _row, plane_loss_faults
from coheal.simulation.actions import Actor, AssignRelay, ReassignTask
from coheal.simulation.delivered_observation import delivered_view
from coheal.simulation.failures import FailureScenario

ARMS = ("COHEAL_SEED", "GDRR_RULE_ON_R1", "GDRR_RULE_PROTECTED_TL", "COHEAL_TWO", "GDRR_RULE_ON_R1_NOSEED")
CENTRAL = {"GDRR_RULE_ON_R1": "R1", "GDRR_RULE_PROTECTED_TL": "protected", "GDRR_RULE_ON_R1_NOSEED": "R1"}
COMPARISONS = (("COHEAL_SEED", "GDRR_RULE_ON_R1"), ("COHEAL_SEED", "GDRR_RULE_PROTECTED_TL"),
               ("GDRR_RULE_ON_R1", "GDRR_RULE_PROTECTED_TL"), ("COHEAL_TWO", "GDRR_RULE_ON_R1_NOSEED"))
STRATA = ("R1_lost", "R2_lost", "both_lost")
METRICS = ("mission_loss", "restored", "capped_delay")
HOST_LOCAL = ("compute", "energy")
CODE_FILES = ("scenarios/architecture_c2.py", "scenarios/correlated_resilience.py",
              "scenarios/seed_value.py", "scenarios/gray_failure_gate.py", "simulation/timeline.py")


@dataclass(frozen=True)
class C2Spec:
    base_seed: int = 20261127              # Day-1 gate systems (development data)
    sizes: tuple[int, ...] = (12, 24, 48)
    development_per_cell: int = 6
    validation_per_cell: int = 4
    bootstrap_replicates: int = 10000

    def gate(self) -> GateSpec:
        return GateSpec(base_seed=self.base_seed, sizes=self.sizes,
                        development_per_cell=self.development_per_cell,
                        validation_per_cell=self.validation_per_cell,
                        include_stochastic=False, bootstrap_replicates=self.bootstrap_replicates)


def controller_alive(state, role_id: str = "R1") -> bool:
    """Co-hosted controller: needs the role's process, host and host-local functions."""
    role = state.instances[role_id].role
    local = replace(role, required_functions=tuple(f for f in role.required_functions if f.name in HOST_LOCAL),
                    required_communication_targets=())
    return role.enabled and operationally_available(local, state.network)


def _actor(action) -> str:
    return action.actor.role_id


class CentralRule:
    """Gates and re-plans the shared dependency rule from one controller location."""

    def __init__(self, placement: str, protected_node: str | None = None, failover_delay: float = 1.0) -> None:
        """``replicated`` (sweep only): replicas in the R1 and R2 processes; if R1's is down at
        the fault, R2's takes over ``failover_delay`` s after the fault (heartbeat detection)."""
        if placement not in ("R1", "protected", "replicated") or (placement == "protected") != (protected_node is not None):
            raise ValueError("Placement 'protected' needs a node; 'R1'/'replicated' must not have one")
        if failover_delay < 0:
            raise ValueError("Failover delay must be nonnegative")
        self.placement, self.node, self.failover_delay = placement, protected_node, failover_delay
        self.log: list[dict] = []

    def host(self, state) -> str | None:
        if self.placement == "protected":
            return self.node
        if controller_alive(state):
            return state.instances["R1"].role.host
        if self.placement == "replicated" and controller_alive(state, "R2"):
            return state.instances["R2"].role.host
        return None

    def _reachable(self, state, controller: str | None, role_id: str) -> bool:
        if controller is None:
            return False
        target = state.instances[role_id].role.host
        return target == controller or state.network.reachable(controller, target)

    def initial(self, script, initial, failed):
        controller = self.host(failed)
        kept = tuple(command for command in script
                     if self._reachable(failed, controller, _actor(command.action)))
        shift = 0.0
        if self.placement == "replicated" and controller is not None and not controller_alive(failed):
            # The R2 replica only starts commanding once it has detected the primary's loss.
            earliest = min((command.time for command in kept), default=None)
            if earliest is not None:
                shift = max(0.0, FAILURE_TIME + self.failover_delay - earliest)
                kept = tuple(replace(command, time=command.time + shift) for command in kept)
        self.log.append({"phase": "post_fault", "controller": controller, "shift": shift,
                         "dropped": [c.action.action_id for c in script
                                     if not self._reachable(failed, controller, _actor(c.action))]})
        return kept

    def replan(self, state, time, bus, actions, script):
        controller = self.host(state)
        covered = {command.action.task_id for command in script
                   if isinstance(command.action, (AssignRelay, ReassignTask))}
        remaining = tuple(sorted(task for task in state.services if task not in covered))
        if controller is None or not remaining:
            self.log.append({"phase": "replan", "time": time, "controller": controller, "commands": []})
            return ()
        views = {role: delivered_view(state, role, bus, time, host_override=item.role.host)
                 for role, item in state.instances.items()}
        bound = tuple(replace(action, actor=Actor(_actor(action), state.instances[_actor(action)].instance_id))
                      for action in actions if _actor(action) in state.instances)
        planned = _script(state, bound, views, mode="dependency", start=time, task_ids=remaining)
        kept = tuple(command for command in planned if self._reachable(state, controller, _actor(command.action)))
        self.log.append({"phase": "replan", "time": time, "controller": controller,
                         "commands": [c.action.action_id for c in kept]})
        return kept


def single_role_faults(system) -> list[tuple[FailureScenario, dict]]:
    """R1 or R2 disabled by its host, compute or energy; its first task fails."""
    state = system.state
    output = []
    for role_id in ("R1", "R2"):
        task = sorted(t for t, service in state.services.items() if role_id in service.task.responsible_role_ids)[0]
        for kind in ("host", "compute", "energy"):
            uavs, resources = _disable(system, role_id, kind)
            fault = FailureScenario(f"{system.system_id}:{role_id}_lost:{kind}", failed_uavs=uavs,
                                    unavailable_resources=resources, failed_services=frozenset({task}))
            output.append((fault, {"stratum": f"{role_id}_lost", "target_role": role_id, "function": kind,
                                   "target_task": [task], "failed_uavs": sorted(uavs),
                                   "unavailable_resources": sorted(resources)}))
    return output


def system_faults(system) -> list[tuple[FailureScenario, dict]]:
    both = [(fault, {**details, "stratum": "both_lost"}) for fault, details in plane_loss_faults(system)]
    return single_role_faults(system) + both


def protected_node(system, faults) -> str:
    """Node never failed in this system's faults, reaching the most recovery hosts pre-fault."""
    failed = set().union(*(fault.failed_uavs for fault, _ in faults))
    state = system.state
    hosts = {item.role.host for item in state.instances.values()}
    candidates = sorted(set(state.network.nodes) - failed)
    if not candidates:
        raise AssertionError("No node lies outside every fault of this system")
    return min(candidates, key=lambda node: (-sum(node == h or state.network.reachable(node, h) for h in hosts),
                                             node))


def run_system(system, generator, policy) -> list[dict]:
    faults = system_faults(system)
    node = protected_node(system, faults)
    rows = []
    for fault, details in faults:
        for arm in ARMS:
            central = (None if arm not in CENTRAL else
                       CentralRule("protected", node) if CENTRAL[arm] == "protected" else CentralRule("R1"))
            start = perf_counter()
            result = evaluate_case(system, fault, arm, generator, placement_policy=policy, central=central)
            row = _row(system, fault, details, arm, result, perf_counter() - start)
            row.pop("events", None)
            row["controller_log"] = central.log if central is not None else None
            row["protected_node"] = node if arm == "GDRR_RULE_PROTECTED_TL" else None
            rows.append(row)
    return rows


def _systems(spec: C2Spec):
    gate = spec.gate()
    generator = gate.generator()
    frozen = gate_manifest(gate)
    systems, excluded = [], []
    for split in frozen:
        for entry in frozen[split]:
            try:
                systems.append(generate_system(entry, generator))
            except AssertionError as error:
                excluded.append({**entry, "reason": str(error)})
    return gate, generator, frozen, systems, excluded


HELDOUT_BASE_SEED = 20261214     # Step 4 (FREEZE.md): fresh generated-system base seed, fixed before generation


def run_architecture_c2(spec: C2Spec, output: Path, progress=None, frozen_policy: dict | None = None) -> dict:
    """Resumable: one rows file per system under output/systems/; existing files are reused.
    ``frozen_policy`` (held-out run): use the development placement policy as is, never refit on these systems."""
    gate, generator, frozen, systems, excluded = _systems(spec)
    policy = (dict(frozen_policy) if frozen_policy is not None else
              fit_placement_policy([item for item in systems if item.split == "development"], generator))
    directory = output / "systems"
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, system in enumerate(systems, 1):
        path = directory / f"{system.system_id.replace(':', '_')}.jsonl"
        if path.exists():
            part = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
            status = "reused"
        else:
            try:
                part = run_system(system, generator, policy)
            except AssertionError as error:
                excluded.append({"system_id": system.system_id, "reason": str(error)})
                continue
            path.write_text("\n".join(json.dumps(row, allow_nan=False, default=str) for row in part) + "\n",
                            encoding="utf-8")
            status = "done"
        rows += part
        if progress is not None:
            progress(f"[{number}/{len(systems)}] {system.system_id}: {status} ({len(part)} rows)")
    root = Path(__file__).resolve().parents[1]
    canonical = json.dumps({"spec": asdict(spec), "manifest": frozen}, sort_keys=True)
    report = {"label": "Step 3b C2: rule-based architecture test (SYNTHETIC; development + validation systems)",
              "spec": asdict(spec), "manifest": frozen, "excluded_systems": excluded,
              "placement_policy": {key: policy[key] for key in ("active_index", "standby_index")},
              "freeze": {"manifest_sha256": sha256(canonical.encode()).hexdigest(),
                         "code_sha256": {name: sha256((root / name).read_bytes()).hexdigest() for name in CODE_FILES}},
              "rows": rows}
    report["summary"] = summarize(rows, spec)
    report["assumptions"] = dict(ASSUMPTIONS)
    if frozen_policy is not None:
        report["label"] = "Step 4 C2: rule-based architecture test (SYNTHETIC; HELD-OUT systems, evaluated once)"
        report["assumptions"]["data"] = ("HELD-OUT systems (fresh base seed in FREEZE.md); both gate splits are "
                                         "held-out; Seed placement policy frozen from the development run")
        report["assumptions"]["hardware"] = "every Seed arm uses the frozen development Seed placement policy"
    return report


ASSUMPTIONS = {
    "nature": "rule-based test of the architecture, NOT trained GDRR",
    "decisions": "identical dependency-checked rule and delivered per-role views in every arm; only the issuing location differs",
    "hardware": "every Seed arm uses the same frozen Seed placement (Step 0 standby ranking, development faults only)",
    "co_hosted_controller": "alive iff R1's process, host and host-local functions (compute, energy) work; commands only reachable roles; re-plans uncommanded tasks after the Seed rebuild",
    "protected": "GDRR_RULE_PROTECTED_TL's node is outside every fault of that system: an EXTRA ASSUMPTION (protected node); topology-limited: commands only roles reachable from it after the fault; NOT an upper bound",
    "bytes": "controller-to-actor command bytes are not added (favours central arms)",
    "data": "development + validation systems of the Day-1 gate; NOT held-out",
    "unit": "generated system; faults paired; system-level bootstrap and exact sign test",
}


def summarize(rows: list[dict], spec: C2Spec) -> dict:
    output = {"comparisons": {}, "arms": {}}
    groups = {f"{stratum}|all": (lambda row, s=stratum: row["stratum"] == s) for stratum in STRATA}
    for stratum in STRATA:
        for size in spec.sizes:
            groups[f"{stratum}|size={size}"] = lambda row, s=stratum, n=size: row["stratum"] == s and row["size"] == n
        for split in ("development", "validation"):
            groups[f"{stratum}|{split}"] = lambda row, s=stratum, p=split: row["stratum"] == s and row["split"] == p
    for key, keep in groups.items():
        selected = [row for row in rows if keep(row) and row["feasible_budget"]]
        if not selected:
            continue
        output["comparisons"][key] = {f"{lhs}-minus-{rhs}|{metric}":
            paired(selected, lhs, rhs, metric, spec.bootstrap_replicates, spec.base_seed + 7)
            for lhs, rhs in COMPARISONS for metric in METRICS}
        arms = {}
        for arm in ARMS:
            chosen = [row for row in selected if row["arm"] == arm]
            by_system = {}
            for row in chosen:
                by_system.setdefault(row["system_id"], []).append(row["mission_loss"])
            losses = [mean(values) for values in by_system.values()]
            arms[arm] = {"fault_rows": len(chosen), "n_systems": len(losses),
                         "mission_loss_mean": mean(losses) if losses else None,
                         "mission_loss_ci95": _bootstrap(losses, spec.bootstrap_replicates, spec.base_seed + 1),
                         "restored": sum(row["restored"] for row in chosen)}
        output["arms"][key] = arms
    return output


def render_report(report: dict) -> str:
    summary = report["summary"]
    lines = [f"# {report['label']}", "",
             "Rule-based test of the ARCHITECTURE, not trained GDRR. Synthetic simulator; durations and costs are assumptions.", "",
             f"- Manifest SHA-256: `{report['freeze']['manifest_sha256']}`",
             f"- Seed placement (frozen, development faults): {report['placement_policy']}",
             f"- Excluded systems: {len(report['excluded_systems'])}", "",
             "Negative Δ = left arm better for loss/delay; positive Δ = left arm better for `restored`.", ""]
    for key in summary["comparisons"]:
        lines += [f"## {key}", "", "| arm | systems | loss mean | 95% CI (systems) | restored/rows |", "|---|---|---|---|---|"]
        for arm, value in summary["arms"][key].items():
            ci = value["mission_loss_ci95"]
            lines.append(f"| {arm} | {value['n_systems']} | {_fmt(value['mission_loss_mean'])} | "
                         f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | {value['restored']}/{value['fault_rows']} |")
        lines += ["", "| contrast | metric | mean Δ | 95% CI | n sys | sys W/T/L | fault W/T/L | sign p |",
                  "|---|---|---|---|---|---|---|---|"]
        for name, result in summary["comparisons"][key].items():
            ci = result["ci95"]
            lines.append(f"| {result['lhs']} − {result['rhs']} | {result['metric']} | {_fmt(result['mean_difference'])} | "
                         f"{'n/a' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'} | {result['n_systems']} | "
                         f"{'/'.join(map(str, result['system_wins_ties_losses']))} | "
                         f"{'/'.join(map(str, result['fault_wins_ties_losses']))} | {_fmt(result['sign_test_p_systems'], 4)} |")
        lines.append("")
    lines += ["## Assumptions", ""] + [f"- **{k}**: {v}" for k, v in report["assumptions"].items()]
    return "\n".join(lines) + "\n"


def save_architecture_c2(report: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name in ("spec", "manifest", "freeze", "excluded_systems", "placement_policy"):
        (output / f"{name}.json").write_text(json.dumps(report[name], indent=2), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"label": report["label"], **report["summary"],
                                                     "assumptions": report["assumptions"]}, indent=2, allow_nan=False),
                                         encoding="utf-8")
    (output / "report.md").write_text(render_report(report), encoding="utf-8")
