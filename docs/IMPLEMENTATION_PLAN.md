# Implementation Plan (frozen initial roadmap)

## Phase 10A controlled dual-health validation

The Phase 10A increment reuses the two-role QMIX controller, Phase 09B monitor, dependency masks, simulated authority, and mission-loss evaluator. It freezes calibration before paired validation and held-out cases and reports response ablations, an oracle comparator, and complete traces. Its operational intervention is a local masked decision rule; its AI intervention is evidence-based and can remain UNKNOWN. The study remains synthetic. A broader claim needs genuinely delivered task/status telemetry, independently trained controller seeds, calibrated fault distributions, and stronger AI-failure diagnosis and recovery assignment.

## MAR-F controlled architecture check

The bounded MAR-F increment uses delivered, timestamped host reports for deterministic role decisions, a staged Seed/cold activation schedule, flexible cold host choice, same-host equivalence checks, and a repeated CPU profile of the Phase 09A selected inference checkpoint. See `docs/EXPERIMENT_PROTOCOL.md` for fixed fault splits, timing and measurement assumptions. These checks do not establish statistical superiority or a distinct Seed capability; broader validation needs calibrated energy, radio and hosting measurements and a real distributed authority implementation.

## Phase 0 — Bootstrap / current state

- Python repository, CLI example, unit tests, pure logic for topology and first-pass feasibility.
- **No learned policy, ns-3 integration, or actual network recovery.**

## Phase 1 — Formal model vs code, offline five-UAV scenario

- Add typed agent--infrastructure dependency graph with functional alternatives, not just the current communication-only shortcut.
- Model Seed **own** prerequisites explicitly, including isolation while R1 remains active.
- Define local observations vs global oracle state, distinguish suspected from confirmed failures.
- Define a list of real, discrete *recovery-enabling actions* and simulate their state transitions (reroute, relay reconfiguration, task reassignment, NOOP).
- Define a critical actionability predicate; test cases including no safe path, no authority, unavailable host, failed Seed, and alternative paths.
- Add deterministic time steps / event log and a dependency trace for every rejected action.
- Keep all failures in tests; verify no erroneous assumption that every dependency-cycle proves deadlock.

## Phase 2 — Placement and independent reconstruction

- Build failure-scenario generator (`F_R`) including correlated shared-dependency failures, and a holdout failure set.
- Calculate scenario coverage `alpha[s, F]` from executable feasibility checks.
- Optimize min-cost placement using exhaustive enumeration for tiny cases (currently supplied), then ILP and scalable greedy for larger cases.
- Compare equal-cost random seed selection, a full hot-standby agent, and no backup.
- Define/implement a **real** recoverer-authority protocol or clearly document an abstract coordinator oracle. Test two partitions and delayed/stale messages.
- Count recovery as actionable only when valid authority **and** a feasible critical action exist.

## Phase 3 — Mission dynamics and risk metrics

- End-to-end service availability, `L_M` (cumulative unavailable service time), recovery latency with censored failures, resource budgets and per-run event logs.
- Paired experiments with identical infrastructure damage, but recovery plane available vs unavailable.
- Vary assumed failure probabilities **after** measuring conditional loss; calculate expected benefit and break-even thresholds.
- Do not infer real-world event probabilities from artificially injected failures.

## Phase 4 — ns-3

- Network adapter: snapshot packet delivery and delay into core topology at decision steps.
- Confirm direction, discovery and partitions under mobility and urban obstruction models.
- Replay deterministic scenarios; validate offline assumptions on ns-3 traces.

## Phase 5 — QMIX and learning baselines

- CTDE QMIX policies for multiple **logical recovery roles**; agents must use only local observations in deployment.
- Action masking, agent AI-health signals, deterministic validation, resource and restoration rewards.
- Ensure that reconstructed instance **replaces the logical role**, not adds an independent learning agent.
- Adapt primary baselines: QMIX (established), GDRR (strong relevant), MATRA (recent). Preserve published methods as much as possible and document differences.
- Separate decision-layer comparison from recovery-plane-survivability comparison.

## Phase 6 — Explainability, ablations and statistical analysis

- Exact dependency/authority trace for every event; SHAP local utility preference *when multiple feasible actions exist*.
- Ablations: no optimized placement, no reconstruction, no health checking, no cooperative learning; test partitions and false suspicions.
- Independent training seeds, paired scenario seeds, confidence intervals and tail-risk measures.

## Phase 09A implementation note

The timed learning environment can now require successful inference-artifact installation as part of simulated Seed activation. The selected policy weights are stored independently of the original active process. Reset and context-checked history restoration are separate options. AI-policy degradation detection remains a separate Phase 09B task. Remote transfer timing and real authority mechanisms remain outside this prototype.

## Phase 09B implementation note

## MAR validation increment

MAR-E adds optimized cold standby and distributed Seed/cold alternatives, removes prospective truth probes from replacement command selection, and records a bounded fault-universe search under CPU, energy, storage, coordination, and credit caps. The dual-role Seed/cold probe restores either original role conditionally with two declared deterministic images. Remaining gates include actual transfer/installation timing in the paired timeline, delayed local task advertisements for every role, repeated and mid-bootstrap faults, host capacity for simultaneous dual-role reconstruction, and a larger topology. Do not elevate the bounded search to an empirical superiority result.

The paired runner now includes two- and three-task faults, a deterministic message bus, local projected evidence for active-role decisions, and optional task/provider locks in the timeline. Actual trained-policy reconstruction is replayed separately through Phase 09A. Replacement follow-up choice still consults a modeled feasibility snapshot, and policy-image transfer timing is not coupled into the paired mission timeline. These gaps remain before a fully decentralized architectural research claim.

Added configurable active-role provisioning, budget-constrained random and design-coverage placement, and paired deterministic mission replay. The initial MAR fixture shows an extra agent restoring a relay failure that isolates the original two roles, and a shared mission-state failure that blocks all arms. A fully matched MAR versus Seeds versus warm standby versus hybrid experiment remains to be implemented; existing `compare` retains its Seed and warm-standby baselines. Larger QMIX training requires a versioned variable-role mixer and replay schema.

Implemented the first controlled AI-health layer: typed dual health, observable verified-outcome windows, frozen training/validation references by difficulty, observation freshness/coverage and drift diagnostics, hysteresis, and monitor-only/fallback/abstain responses. A reconstructed logical role starts a fresh monitor epoch; checkpoint integrity does not imply behavioral health. The controlled demo separates parameter perturbation, input corruption, staleness, distribution shift, ordinary difficulty, and unavailable infrastructure. This is a small synthetic validation fixture, not online retraining, a calibrated deployment detector, or a claim that fallback improves every scenario.

## Implementation gates

Do not move from Phase 1 to 2 until deterministic cases and evidence of actual state transitions pass tests. Do not claim split-brain safety until a real protocol is specified and checked. No paper result can be written before corresponding experiment and its configuration are saved.
# Phase 10B implementation note

The paired AI-health runner uses delayed directed local telemetry, sanitized acknowledgements, a conservative parameter-integrity monitor, and a local feasibility response selector. It compares frozen checkpoint seeds with clean and damaged pairs across operational-only, original dual, diagnosis-only, response-only, combined, fallback, random-alarm, simple-rule, and diagnostic-oracle arms. The monitor does not establish semantic policy health from low task performance alone. Broader topologies and field-calibrated causal estimates remain future work.

## Phase 10C audit note

Audit the frozen Phase 10B held-out report before proposing a new AI-health response algorithm. Distinguish physical recoverability, locally actionable opportunity, policy-damage behavior, alarm timing, and actual mission gain. The bounded branch audit can identify a missed response witness but cannot certify a globally optimal timed recovery policy. If operational-only matches the combined arm and no alarm-time branch improves mission loss, prioritize benchmark and impairment validity before algorithm design.

## Phase 11A implementation note

Evaluate dependency assessment first with fixed R1/R2 hosts and budgets, then compare pre-fault active, cold, and Seed placements under the same declared caps. Treat each generated system as the independent sampling unit and its fault draws as paired repeated measures. Report a budget-infeasible arm without a mission outcome. Separate synthetic provisioning vectors from measured experiment CPU/wall time. A common policy for optimized MAR and same-hardware CoHeal isolates architecture from decision-mechanism effects. Proactive reassignment remains a diagnostic question for a later phase.

