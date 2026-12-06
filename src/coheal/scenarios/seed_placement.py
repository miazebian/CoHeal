"""Experiment P: minimum-cost Recovery Seed placement (paper III-G, Eqs. 22-28) on generated systems.

SYNTHETIC. Plan: artifacts/seed-placement/PLAN-PLACEMENT.md. Every arm uses the same deterministic
dependency rule, the same faults and the same activation model; only WHERE Seeds are placed differs.

Arms
  NO_SEED       no Recovery Seed.
  FIXED         one Seed on a fixed host chosen without dependency analysis (the generator's first
                candidate host, U05; the analogue of the hand-placed D5 Seed in the 5-UAV system).
  RANDOM        as many Seeds as EXACT, on uniformly random eligible hosts (RANDOM_DRAWS draws).
  GREEDY        Eq. 28 greedy set cover on the design failure set F_R.
  EXACT         Eq. 26 minimum-cost set cover on F_R (binary ILP, scipy HiGHS).
  EXTRA_ACTIVE  one extra always-on recovery agent on EXACT's first host (cost-matched redundancy
                control; reported with its own resource vector and budget feasibility).

Placement uses only the pre-mission design set F_R (enumerated from the dependency graph and the
declared failure zones). Test faults are sampled independently and include events outside F_R.
"""

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from random import Random
from statistics import mean
from time import perf_counter
import json

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from coheal.core.dependencies import EntityKind, EntityRef, RecoverySeed, RequiredFunction, operationally_available
from coheal.core.network import InfrastructureResource
from coheal.placement.coverage import greedy_placement
from coheal.placement.survivability import SeedCandidate, evaluate_scenarios
from coheal.reconstruction.authority import AuthorityPermits
from coheal.scenarios import correlated_resilience as cr
from coheal.simulation.actions import Actor, ReassignTask, Reconstruct, apply_action
from coheal.simulation.delivered_observation import delivered_view, publish_local_reports
from coheal.simulation.failover import actionable_activation
from coheal.simulation.failures import FailureScenario, apply_failure
from coheal.simulation.search import search_recovery
from coheal.simulation.timeline import ActivationStages, StandbyCost, TimedCommand, TimedFailure, run_timeline

ARMS = ("NO_SEED", "FIXED", "RANDOM", "GREEDY", "EXACT", "EXTRA_ACTIVE")
SEED_ARMS = ("FIXED", "RANDOM", "GREEDY", "EXACT")
DEVELOPMENT_BASE_SEED = 7310
HELDOUT_BASE_SEED = 20261216      # fixed in PLAN-PLACEMENT.md before any held-out system is generated
RANDOM_DRAWS = 20
BOOTSTRAP = 10000
COSTS = (1, 2, 3)                 # synthetic per-host Seed cost c_s (Eq. 22); not measured
SEARCH_DEPTH, SEARCH_STATES = 6, 3000


@dataclass(frozen=True)
class PSpec:
    sizes: tuple[int, ...] = (12, 24, 48)
    families: tuple[str, ...] = ("diverse", "shared_risk")
    systems_per_cell: int = 5
    correlations: tuple[float, ...] = (0.0, 0.5, 1.0)
    faults_per_level: int = 6        # indices >= faults_per_level // 2 force the loss of R1's host
    zone_failure_p: float = 0.20     # marginal per-node probability through a zone
    node_failure_p: float = 0.05     # independent extra node failures
    resource_failure_p: float = 0.05 # independent compute/power losses on candidate hosts
    split: str = "development"
    base_seed: int = DEVELOPMENT_BASE_SEED
    random_draws: int = RANDOM_DRAWS


@dataclass(frozen=True)
class PSystem:
    base: cr.GeneratedSystem
    names: tuple[str, ...]
    eligible: tuple[str, ...]
    costs: dict
    zones: tuple[tuple[str, ...], ...]
    design: tuple[FailureScenario, ...]


def _seed_int(*parts) -> int:
    return int.from_bytes(sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def manifest(spec: PSpec) -> list[dict]:
    return [{"system_id": f"P-{spec.split}-{size}-{family}-{index}", "size": size, "family": family,
             "index": index, "generator_seed": _seed_int(spec.base_seed, spec.split, size, family, index)}
            for size in spec.sizes for family in spec.families for index in range(spec.systems_per_cell)]


def _r1_tasks(state) -> frozenset[str]:
    return frozenset(task for task, service in state.services.items() if "R1" in service.task.responsible_role_ids)


def build_system(entry: dict) -> PSystem:
    """Phase 11A generator plus: every non-endpoint UAV (except R1's own host) may hold a Seed."""
    base = cr.generate_system(entry, cr.GeneratorSpec())
    state = base.state
    names = tuple(sorted(state.network.nodes))
    n = len(names)
    endpoints = {names[0], names[n - 1]}
    r1_host = state.instances["R1"].role.host
    eligible = tuple(name for name in names if name not in endpoints and name != r1_host)
    resources = dict(state.network.resources)
    budgets = dict(state.budgets)
    for host in eligible:
        for kind in ("compute", "power", "vault"):
            resources.setdefault(f"{kind}:{host}", InfrastructureResource(f"{kind}:{host}", host))
        budgets.setdefault((host, "energy"), 2)
    state = replace(state, network=replace(state.network, resources=resources), budgets=budgets,
                    bootstrap_permits=AuthorityPermits(frozenset(("R1", host) for host in eligible)))
    rng = Random(_seed_int(entry["system_id"], "costs"))
    costs = {f"S:{host}": float(rng.choice(COSTS)) for host in eligible}
    width = max(3, n // 6)
    zones = tuple(tuple(name for name in names[start:start + width] if name not in endpoints)
                  for start in range(0, n, width))
    zones = tuple(zone for zone in zones if zone)
    system = replace(base, state=state)
    tasks = _r1_tasks(state)
    hub = names[3]
    design = [FailureScenario("r1_host", failed_uavs=frozenset({r1_host}), failed_services=tasks),
              FailureScenario("r1_compute", unavailable_resources=frozenset({f"compute:{r1_host}"}), failed_services=tasks),
              FailureScenario("r1_power", unavailable_resources=frozenset({f"power:{r1_host}"}), failed_services=tasks),
              FailureScenario("hub", failed_uavs=frozenset({hub}), failed_services=tasks)]
    for index, zone in enumerate(zones):
        design.append(FailureScenario(f"zone{index}", failed_uavs=frozenset(zone), failed_services=tasks))
        if r1_host not in zone:
            design.append(FailureScenario(f"r1+zone{index}", failed_uavs=frozenset(zone) | {r1_host},
                                          failed_services=tasks))
    return PSystem(system, names, eligible, costs, zones, tuple(design))


def _seed(host: str) -> RecoverySeed:
    return RecoverySeed(host, seed_id=f"S:{host}", bootstrap_roles=("R1",), required_functions=tuple(
        RequiredFunction(kind, (EntityRef(EntityKind.INFRASTRUCTURE, f"{res}:{host}"),))
        for kind, res in (("compute", "compute"), ("energy", "power"), ("vault", "vault"))))


def provision(system: PSystem, hosts: tuple[str, ...]):
    return replace(system.base.state, seeds={f"S:{host}": _seed(host) for host in hosts})


def _candidates(system: PSystem) -> tuple[SeedCandidate, ...]:
    return tuple(SeedCandidate(f"S:{host}", system.costs[f"S:{host}"], (host,)) for host in system.eligible)


def _r1_relays(system: PSystem):
    return tuple(action for action in system.base.actions if action.actor.role_id == "R1")


def alpha(system: PSystem, failures: tuple[FailureScenario, ...]) -> dict:
    """Eq. 24 coverage alpha_{sF}, and which scenarios oblige an R1 rebuild."""
    cases = evaluate_scenarios(provision(system, system.eligible), _candidates(system), failures,
                               _r1_relays(system))
    out = {}
    for case in cases:
        required = "R1" in dict(case.required_tasks)
        out[case.failure.scenario_id] = {"required": required,
                                         "alpha": {seed: case.alpha(seed) for seed in system.costs}}
    return out


def solve_exact(costs: dict, coverage: dict, obligations: set) -> tuple[tuple[str, ...], float] | None:
    """Eq. 26 as a binary ILP (HiGHS via scipy)."""
    if not obligations:
        return (), 0.0
    seeds = sorted(costs)
    rows = sorted(obligations)
    matrix = np.array([[1.0 if row in coverage[seed] else 0.0 for seed in seeds] for row in rows])
    if (matrix.sum(axis=1) == 0).any():
        return None
    result = milp(np.array([costs[seed] for seed in seeds]),
                  constraints=LinearConstraint(matrix, lb=np.ones(len(rows)), ub=np.full(len(rows), np.inf)),
                  integrality=np.ones(len(seeds)), bounds=Bounds(0, 1))
    if not result.success:
        return None
    chosen = tuple(seed for seed, value in zip(seeds, result.x) if value > 0.5)
    return chosen, float(sum(costs[seed] for seed in chosen))


def place(system: PSystem) -> dict:
    """All placements are fixed here, from F_R only, before any test fault is drawn."""
    started = perf_counter()
    table = alpha(system, system.design)
    alpha_seconds = perf_counter() - started
    obligations = {sid for sid, row in table.items() if row["required"] and any(row["alpha"].values())}
    uncoverable = sorted(sid for sid, row in table.items() if row["required"] and not any(row["alpha"].values()))
    coverage = {seed: {sid for sid in obligations if table[sid]["alpha"][seed]} for seed in system.costs}
    started = perf_counter()
    exact = solve_exact(system.costs, coverage, obligations)
    exact_seconds = perf_counter() - started
    started = perf_counter()
    greedy = greedy_placement(system.costs, coverage, obligations)
    greedy_seconds = perf_counter() - started
    if exact is None or greedy is None:
        raise AssertionError(f"Coverable obligations could not be covered in {system.base.system_id}")
    host = lambda seed: seed.removeprefix("S:")
    # Activation priority: lowest cost first, then name (Eq. 32 with J = c_s; deterministic).
    order = lambda seeds: tuple(host(s) for s in sorted(seeds, key=lambda s: (system.costs[s], s)))
    exact_hosts, greedy_hosts = order(exact[0]), order(greedy.selected)
    k = max(1, len(exact_hosts))
    rng = Random(_seed_int(system.base.system_id, "random-placement"))
    random_draws = [tuple(rng.sample(system.eligible, k)) for _ in range(RANDOM_DRAWS)]
    fixed = system.base.candidates[0]
    cost = lambda hosts: float(sum(system.costs[f"S:{h}"] for h in hosts))
    return {"design_scenarios": sorted(table), "obligations": sorted(obligations), "uncoverable": uncoverable,
            "placements": {"NO_SEED": (), "FIXED": (fixed,), "GREEDY": greedy_hosts, "EXACT": exact_hosts},
            "random_draws": random_draws,
            "cost": {"NO_SEED": 0.0, "FIXED": cost((fixed,)), "GREEDY": cost(greedy_hosts), "EXACT": exact[1],
                     "RANDOM": mean(cost(d) for d in random_draws)},
            "design_coverage": {name: _coverage(table, obligations, hosts) for name, hosts in
                                (("FIXED", (fixed,)), ("GREEDY", greedy_hosts), ("EXACT", exact_hosts), ("NO_SEED", ()))}
                               | {"RANDOM": mean(_coverage(table, obligations, d) for d in random_draws)},
            "seconds": {"alpha": alpha_seconds, "exact": exact_seconds, "greedy": greedy_seconds},
            "eligible": len(system.eligible)}


def _coverage(table: dict, obligations: set, hosts) -> float:
    if not obligations:
        return 1.0
    return mean(float(any(table[sid]["alpha"].get(f"S:{h}", 0) for h in hosts)) for sid in obligations)


def sample_fault(system: PSystem, spec: PSpec, rho: float, index: int) -> tuple[FailureScenario, dict]:
    rng = Random(_seed_int(system.base.system_id, rho, index, spec.base_seed, "fault"))
    endpoints = {system.names[0], system.names[-1]}
    failed = set()
    for zone in system.zones:
        common = rng.random() < spec.zone_failure_p
        use_common = rng.random() < rho
        for node in zone:
            if (common if use_common else rng.random() < spec.zone_failure_p):
                failed.add(node)
    for node in system.names:
        if node not in endpoints and rng.random() < spec.node_failure_p:
            failed.add(node)
    resources = set()
    for host in (*system.eligible, system.base.state.instances["R1"].role.host):
        for kind in ("compute", "power"):
            if rng.random() < spec.resource_failure_p:
                resources.add(f"{kind}:{host}")
    forced = index >= spec.faults_per_level // 2
    if forced:
        failed.add(system.base.state.instances["R1"].role.host)
    fault = FailureScenario(f"{system.base.system_id}:rho{rho}:f{index}", failed_uavs=frozenset(failed),
                            unavailable_resources=frozenset(resources),
                            failed_services=_r1_tasks(system.base.state))
    return fault, {"rho": rho, "index": index, "r1_host_forced": forced,
                   "failed_uavs": sorted(failed), "unavailable_resources": sorted(resources)}


def run_seed_arm(system: PSystem, fault: FailureScenario, hosts: tuple[str, ...]) -> dict:
    """Dependency rule + Seeds at ``hosts`` (priority order). Mirrors correlated_resilience.evaluate_case."""
    initial = provision(system, hosts)
    actions = system.base.actions
    failed = apply_failure(initial, fault)
    views, bus = cr._delivered(initial, failed)
    script = cr._script(initial, actions, views, mode="dependency")
    plans, chosen = {}, None
    if hosts and views["R1"].operational != 1:
        # Each surviving Seed verifies its own candidate configuration before activation (III-H2);
        # the first verified one in priority order activates. Same rule for every placement arm.
        attempts = [(h, Reconstruct("recover:R1", f"S:{h}", "R1", h, "R1-replacement", 1)) for h in hosts]
        chosen = next(((h, a) for h, a in attempts if actionable_activation(failed, a, _r1_relays(system))), None)
        if chosen is None:
            chosen = next(((h, a) for h, a in attempts if failed.network.is_operational(h)), None)
        if chosen is not None:
            script = (*script, TimedCommand(cr.FAILURE_TIME + 1.0, chosen[1], 32, 16))
            plans[chosen[1].action_id] = ActivationStages(chosen[0], chosen[0], cr.POLICY_BYTES, cr.POLICY_BYTES)
    host = chosen[0] if chosen else None

    def activated(state, time, action):
        publish_local_reports(state, bus, time, receivers=(host,))

    def first_decision(state, time, activation):
        bus.advance(time, reachable=state.network.reachable)
        view = delivered_view(state, "R1", bus, time, host_override=host)
        bound = tuple(replace(action, actor=Actor("R1", state.instances["R1"].instance_id))
                      for action in actions if action.actor.role_id == "R1")
        return cr._script(state, bound, {"R1": view}, mode="dependency", start=time)

    timeline = run_timeline(initial, system.base.mission, script, (TimedFailure(cr.FAILURE_TIME, fault),),
        failure_time=cr.FAILURE_TIME, horizon=cr.HORIZON, critical_actions=(), lock_shared_resources=True,
        skip_redundant_activation=True,
        standby=StandbyCost(cr.POLICY_BYTES * len(hosts), 0, 0.5 * len(hosts)),
        activation_stages=plans, on_activation_complete=activated, on_first_decision=first_decision)
    r1_tasks = _r1_tasks(system.base.state)
    return {"mission_loss": timeline.cumulative_mission_loss,
            "restored": timeline.time_to_full_mission is not None,
            "r1_tasks_restored": all(timeline.services_available_at_horizon[t] for t in r1_tasks),
            "rebuilt": any(event.kind == "reconstruction" and event.subject == "recover:R1"
                           and event.outcome.startswith("replacement installed") for event in timeline.events),
            "activated_on": host,
            "selected_commands": [command.action.action_id for command in script]}


def run_extra_active(system: PSystem, fault: FailureScenario, host: str) -> dict:
    variant = replace(system.base, candidates=(host,))
    row = cr.evaluate_case(variant, fault, "MAR_OPTIMIZED", cr.GeneratorSpec(),
                           placement_policy={"active_index": 0, "standby_index": 0})
    out = row["outcome"]
    return {"mission_loss": out["mission_loss"], "restored": out["restored"],
            "r1_tasks_restored": not (set(out["unresolved_tasks"]) & _r1_tasks(system.base.state)),
            "rebuilt": None, "activated_on": host, "selected_commands": out["selected_commands"]}


def deadlock_status(system: PSystem, fault: FailureScenario, hosts: tuple[str, ...]) -> str:
    """Eq. 16-17 by bounded search over relays, reassignment and this arm's Seed rebuilds."""
    initial = provision(system, hosts)
    failed = apply_failure(initial, fault)
    catalog = list(system.base.actions)
    for task in failed.services:
        # A role takes a task over itself (same form as the dependency rule's "delegate" command).
        for role in ("R1", "R2"):
            catalog.append(ReassignTask(f"take:{task}:{role}", Actor(role, initial.instances[role].instance_id),
                                        task, role))
    for h in hosts:
        catalog.append(Reconstruct(f"rebuild:{h}", f"S:{h}", "R1", h, "R1-search", 1))
    if hosts:
        # A rebuilt R1 acts under its new instance identity; give the search its commands too.
        rebuilt = Actor("R1", "R1-search")
        catalog += [replace(action, action_id="rebuilt:" + action.action_id, actor=rebuilt)
                    for action in system.base.actions if action.actor.role_id == "R1"]
        catalog += [ReassignTask(f"take:{task}:R1(rebuilt)", rebuilt, task, "R1") for task in failed.services]
    result = search_recovery(failed, tuple(catalog), max_depth=SEARCH_DEPTH, max_states=SEARCH_STATES)
    return result.status.value


def predicted_ars(table_row: dict, hosts) -> int | None:
    if not table_row["required"]:
        return None
    return int(any(table_row["alpha"].get(f"S:{h}", 0) for h in hosts))


def run(spec: PSpec, progress=None, workers: int = 1) -> dict:
    rows, systems = [], []
    entries = manifest(spec)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_system, entry, spec): entry["system_id"] for entry in entries}
            done = {}
            for future in as_completed(futures):
                done[futures[future]] = future.result()
                if progress:
                    progress(futures[future])
        results = [done[entry["system_id"]] for entry in entries]   # manifest order, not completion order
    else:
        results = []
        for entry in entries:
            results.append(run_system(entry, spec))
            if progress:
                progress(entry["system_id"])
    for system_row, system_rows in results:
        systems.append(system_row)
        rows.extend(system_rows)
    return {"experiment": "seed_placement", "split": spec.split, "spec": asdict(spec), "systems": systems,
            "rows": rows}


def run_system(entry: dict, spec: PSpec) -> tuple[dict, list[dict]]:
    rows = []
    try:
        system = build_system(entry)
    except AssertionError as error:
        return {"system_id": entry["system_id"], "excluded": str(error)}, []
    placement = place(system)
    system_row = {"system_id": entry["system_id"], "size": entry["size"], "family": entry["family"],
                  "graph_digest": system.base.graph_digest, **placement}
    if True:
        for rho in spec.correlations:
            for index in range(spec.faults_per_level):
                fault, details = sample_fault(system, spec, rho, index)
                failed = apply_failure(system.base.state, fault)
                r1_lost = not operationally_available(failed.instances["R1"].role, failed.network)
                table_row = alpha(system, (fault,))[fault.scenario_id]
                row = {"system_id": entry["system_id"], "size": entry["size"], "family": entry["family"],
                       "fault": details, "r1_lost": r1_lost, "rebuild_required": table_row["required"],
                       "arms": {}}
                for arm, hosts in placement["placements"].items():
                    result = run_seed_arm(system, fault, hosts)
                    result["predicted_ars"] = predicted_ars(table_row, hosts)
                    result["deadlock"] = deadlock_status(system, fault, hosts)
                    row["arms"][arm] = result
                draws = []
                for hosts in placement["random_draws"]:
                    result = run_seed_arm(system, fault, hosts)
                    result["predicted_ars"] = predicted_ars(table_row, hosts)
                    draws.append(result)
                row["arms"]["RANDOM"] = {
                    "mission_loss": mean(d["mission_loss"] for d in draws),
                    "restored": mean(float(d["restored"]) for d in draws),
                    "r1_tasks_restored": mean(float(d["r1_tasks_restored"]) for d in draws),
                    "rebuilt": mean(float(d["rebuilt"]) for d in draws),
                    "predicted_ars": (None if table_row["required"] is False
                                      else mean(d["predicted_ars"] for d in draws)),
                    "agreement": (None if not table_row["required"] else
                                  mean(float(bool(d["predicted_ars"]) == bool(d["rebuilt"] and d["r1_tasks_restored"]))
                                       for d in draws)),
                    "deadlock": deadlock_status(system, fault, placement["random_draws"][0])}
                top = placement["placements"]["EXACT"][0] if placement["placements"]["EXACT"] else system.base.candidates[0]
                row["arms"]["EXTRA_ACTIVE"] = run_extra_active(system, fault, top)
                rows.append(row)
    return system_row, rows


# ---------------------------------------------------------------- summary

def _bootstrap(values: list[float], seed: int) -> dict:
    if not values:
        return {"mean": None, "ci95": None, "n": 0}
    rng = Random(seed)
    estimates = sorted(mean(rng.choice(values) for _ in values) for _ in range(BOOTSTRAP))
    return {"mean": mean(values), "ci95": [estimates[int(.025 * BOOTSTRAP)], estimates[int(.975 * BOOTSTRAP) - 1]],
            "n": len(values)}


def _per_system(rows, arm, metric, keep):
    out = {}
    for row in rows:
        if keep(row):
            value = row["arms"][arm][metric]
            if value is not None:
                out.setdefault(row["system_id"], []).append(float(value))
    return {sid: mean(v) for sid, v in out.items()}


LOWER_BETTER = {"mission_loss"}


def contrast(rows, lhs, rhs, metric, keep, seed):
    """W/T/L are systems where ``lhs`` is better / equal / worse (direction depends on the metric)."""
    a, b = _per_system(rows, lhs, metric, keep), _per_system(rows, rhs, metric, keep)
    diffs = [a[s] - b[s] for s in sorted(set(a) & set(b))]
    result = _bootstrap(diffs, seed)
    sign = 1 if metric in LOWER_BETTER else -1
    result["wins_ties_losses"] = [sum(sign * d < -1e-9 for d in diffs), sum(abs(d) <= 1e-9 for d in diffs),
                                  sum(sign * d > 1e-9 for d in diffs)]
    return result


ENDPOINTS = (("P1", "EXACT", "RANDOM", "mission_loss", "lower"),
             ("P2", "EXACT", "FIXED", "mission_loss", "lower"),
             ("P3", "EXACT", "RANDOM", "r1_tasks_restored", "higher"))


def summarize(report: dict) -> dict:
    rows = report["rows"]
    strata = {"r1_lost": lambda r: r["r1_lost"], "all": lambda r: True,
              "r1_lost_outside_design": lambda r: r["r1_lost"] and not r["fault"]["r1_host_forced"]}
    out = {"endpoints": {}, "arms": {}, "secondary": {}, "robustness": {}}
    for name, lhs, rhs, metric, direction in ENDPOINTS:
        c = contrast(rows, lhs, rhs, metric, strata["r1_lost"], 17)
        ci = c["ci95"]
        c["confirmed"] = bool(ci) and (ci[1] < 0 if direction == "lower" else ci[0] > 0)
        out["endpoints"][name] = {"lhs": lhs, "rhs": rhs, "metric": metric, "direction": direction, **c}
    for stratum, keep in strata.items():
        out["arms"][stratum] = {arm: {metric: _bootstrap(list(_per_system(rows, arm, metric, keep).values()), 23)
                                      for metric in ("mission_loss", "r1_tasks_restored", "restored")}
                                for arm in ARMS}
    for arm in ARMS:
        if arm == "EXACT":
            continue
        out["secondary"][f"EXACT-{arm}"] = {
            metric: contrast(rows, "EXACT", arm, metric, strata["r1_lost"], 29)
            for metric in ("mission_loss", "r1_tasks_restored")}
    deadlock = {}
    for arm in ARMS[:-1]:
        statuses = [row["arms"][arm]["deadlock"] for row in rows]
        deadlock[arm] = {s: statuses.count(s) for s in sorted(set(statuses))}
        if arm != "RANDOM":   # consistency of the search verdict with the simulated outcome
            deadlock[arm]["deadlock_but_restored"] = sum(row["arms"][arm]["deadlock"] == "DEADLOCK"
                                                         and row["arms"][arm]["restored"] for row in rows)
            deadlock[arm]["recoverable_not_restored"] = sum(row["arms"][arm]["deadlock"] == "RECOVERABLE"
                                                            and not row["arms"][arm]["restored"] for row in rows)
    out["deadlock"] = deadlock
    agreement = {}
    for arm in ("FIXED", "GREEDY", "EXACT"):
        # Observed actionable rebuild: the Seed rebuilt R1 AND R1's tasks were restored by the horizon.
        pairs = [(row["arms"][arm]["predicted_ars"],
                  row["arms"][arm]["rebuilt"] and row["arms"][arm]["r1_tasks_restored"]) for row in rows
                 if row["rebuild_required"] and row["arms"][arm]["predicted_ars"] is not None]
        agreement[arm] = {"n": len(pairs), "agree": sum(bool(p) == bool(o) for p, o in pairs),
                          "pred1_obs0": sum(bool(p) and not o for p, o in pairs),
                          "pred0_obs1": sum((not p) and bool(o) for p, o in pairs)}
    out["prediction_vs_observation"] = agreement
    systems = [s for s in report["systems"] if "excluded" not in s]
    out["placement"] = {
        "n_systems": len(systems), "excluded": [s for s in report["systems"] if "excluded" in s],
        "greedy_equals_exact_cost": sum(abs(s["cost"]["GREEDY"] - s["cost"]["EXACT"]) < 1e-9 for s in systems),
        "greedy_cost_gap_max": max((s["cost"]["GREEDY"] - s["cost"]["EXACT"] for s in systems), default=None),
        "mean_cost": {arm: mean(s["cost"][arm] for s in systems) for arm in ("FIXED", "RANDOM", "GREEDY", "EXACT")},
        "mean_seeds": {arm: mean(len(s["placements"][arm]) for s in systems) for arm in ("FIXED", "GREEDY", "EXACT")},
        "design_coverage": {arm: mean(s["design_coverage"][arm] for s in systems)
                            for arm in ("NO_SEED", "FIXED", "RANDOM", "GREEDY", "EXACT")},
        "uncoverable_design_scenarios": sum(len(s["uncoverable"]) for s in systems),
        "seconds_by_size": {size: {k: mean(s["seconds"][k] for s in systems if s["size"] == size)
                                   for k in ("alpha", "exact", "greedy")}
                            for size in sorted({s["size"] for s in systems})}}
    for size in sorted({s["size"] for s in systems}):
        for family in sorted({s["family"] for s in systems}):
            keep = lambda r, size=size, family=family: r["r1_lost"] and r["size"] == size and r["family"] == family
            out["robustness"][f"n={size},{family}"] = {
                f"EXACT-{rhs}": contrast(rows, "EXACT", rhs, "mission_loss", keep, 31)
                for rhs in ("RANDOM", "FIXED", "NO_SEED")}
    for rho in sorted({r["fault"]["rho"] for r in rows}):
        keep = lambda r, rho=rho: r["r1_lost"] and r["fault"]["rho"] == rho
        out["robustness"][f"rho={rho}"] = {f"EXACT-{rhs}": contrast(rows, "EXACT", rhs, "mission_loss", keep, 37)
                                           for rhs in ("RANDOM", "FIXED", "NO_SEED")}
    return out


def _fmt(c):
    if c.get("mean") is None:
        return "n/a"
    ci = c["ci95"]
    text = f"{c['mean']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    if "wins_ties_losses" in c:
        text += " W/T/L " + "/".join(map(str, c["wins_ties_losses"]))
    return text


def render(report: dict, summary: dict) -> str:
    held = report["split"] == "held_out"
    lines = [f"# Experiment P: Recovery Seed placement ({'HELD-OUT' if held else 'DEVELOPMENT'} data; SYNTHETIC)", "",
             "Same dependency rule, faults and activation model in every arm; only Seed placement differs. "
             "Sampling unit: generated system (per-system mean over its faults, then system-level bootstrap, "
             f"{BOOTSTRAP} replicates). Seed costs c_s in {{1,2,3}} and failure probabilities are synthetic "
             "assumptions. Seed choice at activation uses a pre-activation verification of each candidate "
             "configuration (III-H2), the same for every arm.", ""]
    p = summary["placement"]
    lines += ["## Placement (from the design set F_R only)", "",
              f"- systems: {p['n_systems']} (excluded: {len(p['excluded'])}); uncoverable design scenarios: "
              f"{p['uncoverable_design_scenarios']}",
              f"- mean Seeds: {p['mean_seeds']}; mean cost: { {k: round(v, 2) for k, v in p['mean_cost'].items()} }",
              f"- coverage of F_R obligations: { {k: round(v, 3) for k, v in p['design_coverage'].items()} }",
              f"- greedy cost = exact cost in {p['greedy_equals_exact_cost']}/{p['n_systems']} systems; "
              f"max gap {p['greedy_cost_gap_max']}",
              f"- solver seconds by size: {json.dumps(p['seconds_by_size'])}", ""]
    lines += ["## Pre-declared endpoints (R1-lost test faults; EXACT minus comparator)", "",
              "| test | comparator | metric | difference [95% CI] | confirmed |", "|---|---|---|---|---|"]
    for name, e in summary["endpoints"].items():
        lines.append(f"| {name} | {e['rhs']} | {e['metric']} ({e['direction']} better) | {_fmt(e)} | "
                     f"{'yes' if e['confirmed'] else 'no'} |")
    lines += ["", "## Arm means per stratum (per-system means; 95% CI)", ""]
    for stratum, arms in summary["arms"].items():
        lines += [f"### {stratum}", "", "| arm | mission loss | R1 tasks restored | full mission restored |",
                  "|---|---|---|---|"]
        for arm, m in arms.items():
            cell = lambda c: "n/a" if c["mean"] is None else f"{c['mean']:.3f} [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]"
            lines.append(f"| {arm} | {cell(m['mission_loss'])} | {cell(m['r1_tasks_restored'])} | {cell(m['restored'])} |")
        lines.append("")
    lines += ["## Secondary: EXACT minus each arm (R1-lost)", ""]
    for key, metrics in summary["secondary"].items():
        lines.append(f"- {key}: loss {_fmt(metrics['mission_loss'])}; R1 restored {_fmt(metrics['r1_tasks_restored'])}")
    lines += ["", "## Robustness (EXACT minus comparator, mission loss, R1-lost)", ""]
    for key, metrics in summary["robustness"].items():
        lines.append(f"- {key}: " + "; ".join(f"{k} {_fmt(v)}" for k, v in metrics.items()))
    lines += ["", "## Deadlock (Eq. 17, bounded search depth "
              f"{SEARCH_DEPTH}, {SEARCH_STATES} states; INCONCLUSIVE = bound reached)", ""]
    for arm, counts in summary["deadlock"].items():
        lines.append(f"- {arm}: {counts}")
    lines += ["", "## Predicted survivability (Eq. 20) vs observed rebuild-and-restore", ""]
    for arm, a in summary["prediction_vs_observation"].items():
        lines.append(f"- {arm}: agree {a['agree']}/{a['n']}; predicted yes but not restored {a['pred1_obs0']}; "
                     f"predicted no but restored {a['pred0_obs1']}")
    return "\n".join(lines) + "\n"


def save(report: dict, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    summary = summarize(report)
    (output / "systems.json").write_text(json.dumps(report["systems"], indent=1, default=list), encoding="utf-8")
    with (output / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for row in report["rows"]:
            handle.write(json.dumps(row, default=list) + "\n")
    (output / "summary.json").write_text(json.dumps(summary, indent=1, default=list), encoding="utf-8")
    (output / "report.md").write_text(render(report, summary), encoding="utf-8")
    return summary
