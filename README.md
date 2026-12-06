# CoHeal — Research Implementation Starter

**Dependency-Aware Multi-Agent Co-Recovery for Resilient Distributed Autonomous Systems**

This repository is an **initial, reproducible Python research scaffold** derived from the CoHeal methodology. It is intentionally an early prototype, not an implementation of the complete paper.

## What works in v0.1

- Directed UAV network connectivity with per-link delivery-ratio and delay thresholds.
- Typed UAV, recovery-agent, Recovery Seed, and infrastructure relationships. Operational availability requires a live host and a feasible alternative for every required function.
- Independent Recovery Seed dependencies, reconstruction-host checks, and prospective critical-action feasibility.
- Typed recovery tasks and immediate action checks for operational availability, capability, access, resources, and prerequisites. The evaluator reports blocked assignments and distinguishes unmet requirements from unknown evidence.
- **Explicit authority gating**: a replacement cannot count as actionable without an externally granted permit.
- A deterministic five-UAV example covering normal operation, relay failure and an alternate route, Seed isolation, shared dependency loss, and reconstruction prerequisites.
- Executable relay assignment, physical route activation, recovery-task reassignment, Seed reconstruction, and NOOP. Transitions produce a new snapshot and an event with the resulting service status.
- Bounded breadth-first search finds a recovery sequence or reports exhaustive deadlock, inconclusive exploration, or an empty blocked set. The demo includes both authorized reconstruction and recovery over an alternate path. In both cases D5 restores the communication service while failed D3 stays down.
- Scenario-derived actionable recovery survivability and fixed minimum-cost Seed placement. Exact weighted set cover and a greedy alternative use the same matrix computed by replaying faults and checking each Seed–host pair.
- Scripted discrete-event recovery with weighted mission availability, exact interval-by-interval mission loss, separate recovery-plane and service timing, and separate standby and runtime ledgers.
- Paired synthetic comparison of no backup, conventional warm standby, random Seeds, optimized Seeds, and budget-matched warm standby, with frozen deployments and held-out faults.
- Two-role cooperative environment with numeric local observations, feasibility masks, delayed joint actions, shared training reward, and centralized episode diagnostics.
- Optional CPU PyTorch QMIX with shared recurrent utilities, monotonic centralized mixing, masked Double-Q replay, and independent checkpoint evaluation. Existing offline demos retain their standard-library-only setup.
- Separate operational and AI-policy health states, with evidence-limited sliding-window monitoring, difficulty-adjusted frozen validation references, drift diagnostics, hysteresis, and mask-preserving fallback/abstention modes.

### Important scope limits

- The authority permit is **injected test data**, not a distributed quorum, lease, fencing, election, or consensus protocol. **Do not claim split-brain safety from this placeholder**.
- Connectivity and dependency evaluations use an offline network snapshot. A modeled status report requires directed reachability from the reporter. Missing reports leave remote status unknown.
- Search is an offline diagnostic over a fixed, finite action catalog and supplied simulation evidence. A deadlock result applies to that model. A blocked assignment, missing evidence, or a search cutoff cannot by itself establish deadlock.
- Simulated actions change routing and service configuration. Physical link feasibility and action capabilities are supplied as scenario inputs. The model does not simulate radio propagation or physical UAV repair.
- `ns-3`, MATRA, GDRR, SHAP, and realistic failure probabilities are **not implemented**.
- The demonstration is **not an experimental result** and should not be cited as evidence that CoHeal outperforms baselines.

## Quick start (Windows PowerShell)

```powershell
cd CoHeal
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m coheal demo
python -m unittest discover -s tests -v
```

If PowerShell restricts activating virtual environments, use `.venv\Scripts\python.exe` in place of `python` (e.g. `.venv\Scripts\python.exe -m pip install -e .`).

On Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m coheal demo
python -m unittest discover -s tests -v
```

Run `python -m coheal demo --json` for the initial states, attempted actions, witness transitions, final service status, and explored-state counts for all six recovery cases.
The `seed_placement` output includes the finite failure family, per-host bootstrap and action checks, coverage matrix, exact and greedy plans, and separate service-restoration searches. The illustrative costs are synthetic standby units. Coverage applies to the supplied scenarios that have both a lost recovery role and a pending assigned critical task.

The `mission_timeline` output contains three matched five-UAV scripts with time in seconds. All lose D3 at 2 s. Case A has a counterfactual management link that keeps R1 operational. Case B has an isolated R1 and no usable replacement. Case C has an authorized Seed. The report labels the durations, resource charges, and metrics **SYNTHETIC VALIDATION DATA**. The timeline executor uses scripts supplied by the caller and does not use BFS to choose actions.

Run `python -m coheal compare` for the paired failover table and budget sensitivity, or `python -m coheal compare --json` for full event traces and metrics. The default random seed is 7 and suspicion delay is 1 s. Override them with `--random-seed` and `--suspicion-delay`. All five architectures use the same topology, faults, and one-step decision rule. The Phase 05 management-link counterfactual remains in the separate demo.

Run `python -m coheal rl-demo` or `python -m coheal rl-demo --json --seed 7` for synthetic cooperative, Seed-reconstruction, and seeded random-valid episodes. Deployable policies consume only their role's observation row and action mask. Shared reward, complete state, and trajectory diagnostics are training inputs. Mission loss is reported separately from reward.

### QMIX on Windows PowerShell

With the virtual environment active, install the CPU PyTorch wheel and project extra, then run the smoke configuration.

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[qmix]"
python -m coheal qmix-train --episodes 64 --seed 7 --output artifacts/qmix-smoke
python -m coheal qmix-eval artifacts/qmix-smoke/model.pt --seed 101 --output artifacts/qmix-smoke/evaluation.json
python -m unittest discover -s tests -v
```

Use a fresh output directory for each training run. `qmix-train --help` lists the network, optimizer, replay, exploration, and discount settings. Defaults use 32 GRU units, 16 mixer units, 32 hypernetwork units, Adam at 0.001, gamma 0.99, batches of four episodes, replay capacity 128, and target copies every ten updates. Epsilon decays from 1 to 0.05 across 48 episodes. The reference discount interval is one second.

`model.pt` contains the versioned online agent and mixer state dictionaries. `config.json` records hyperparameters, tensor dimensions and feature order, role and action order, seed, and PyTorch version. `training.jsonl` contains one row per episode. The checkpoint supports evaluation and loading policy weights, with no optimizer or replay state for resuming training. Evaluation uses only the agent weights for action selection and reports QMIX, the rule-based policy, and seeded random-valid behavior on matched synthetic episodes.

### Matched reward validation

```powershell
python -m coheal qmix-validate --output artifacts/qmix-validation --episodes 72 --seeds 7 19 31 --diversity 6 --outage-weight 0.5
python -m coheal qmix-eval artifacts/qmix-validation/outage_aware/seed-7/model.pt --design artifacts/qmix-validation/design.json
```

The validation command freezes distinct training, validation, and held-out splits. It trains both reward arms with the same seeds and update budget, and evaluates both under one reference reward. The original reward remains available with `qmix-train --outage-weight 0`. Use `--updates-per-episode`, `--episodes`, `--diversity`, `--validation-interval`, and `--reward-weights` to configure the run. The reward-weights option accepts a JSON object for the existing components. The run saves `design.json`, `summary.json`, `learning-curves.csv`, and per-seed training, validation, and held-out logs. Restorations on successful episodes have measured times. Unresolved episodes keep null restoration times and contribute loss through the horizon.

For the Phase 08C priced-route benchmark and a moderately longer CPU sweep, run:

```powershell
python -m coheal qmix-validate --benchmark --outage-weights 0 0.1 0.25 0.5 --episodes 120 --validation-interval 24 --seeds 7 19 31 --output artifacts/qmix-phase08c
```

The opt-in benchmark introduces fast and slow routes with explicit time, energy, and byte costs. It preserves the model input dimensions and the original demos. Reports group results by difficulty and failure category, include NOOP rates and legal-relay NOOP counts, and include a horizon-capped delay that accounts for unresolved episodes alongside observed restoration times.

Run the matched Phase 08D information ablation with:

```powershell
python -m coheal qmix-validate --observation-ablation --outage-weight 0.25 --episodes 72 --seeds 7 19 31 --output artifacts/qmix-phase08d
```

The resource-aware arm exposes local action quotes and delivered peer advertisements. Both arms model the same advertisement traffic and fees. Use `--outage-weight 0` for the original reward or configure delay, expiry, bytes and deterministic loss with the `--message-*` options. Evaluation uses the observation schema and message configuration saved in the checkpoint metadata. Existing checkpoints retain their legacy schema.

### Phase 10A paired dual-health validation

Phase 10B adds a separate delivered-evidence and response experiment:

```powershell
python -m coheal health-causal --experiment artifacts/qmix-matra-stability --output artifacts/health-causal-phase10b
```

It uses three independently trained capacity checkpoints and paired development, calibration, validation, and new held-out synthetic cases. Timestamped local reports and sanitized action acknowledgements use a directed delayed message bus. The conservative monitor treats poor progress and rejected actions as ambiguous; a repeated local parameter-integrity mismatch is direct damage evidence. The response selector checks local task evidence, legal masks, costs, and delivered peer health. `report.json`, `report.txt`, and `traces.json` retain every arm, episode, and selected decision trace. The operational override can render an injected policy fault behaviorally inert, so raw QMIX and AI-only ablations and clean paired counterfactuals are included. Findings remain descriptive for the fixed five-UAV synthetic family.

Phase 10C audits that experiment offline:

```powershell
python -m coheal health-opportunity --source artifacts/health-causal-phase10b-final-v4/report.json --output artifacts/health-opportunity-phase10c
```

The audit replays every new held-out episode with local observations, masks, Q-values, diagnosis, selected actions, execution events, and mission timing. It runs the finite physical recovery search after the fault and controlled one-action branches from matched pre-decision states. Timed witness schedules are checked with real action durations. These offline checks are separate from deployable policy decisions. Bounded branches and untimed BFS do not establish a global timed optimum. Explicit positive and negative mechanism controls are reported separately from held-out performance.

In the frozen Phase 10B held-out report, 720 episodes are the 60 checkpoint/seed/case units evaluated under 12 arms. All four operational-only non-restorations have untimed physical witnesses; three lose all locally permitted actions through missing telemetry, and one has a legal timed two-action recovery witness. The combined AI-health arm had no mission improvement over operational-only and no better one-action branch at its alarm decisions. The audit therefore does not establish independent mission value for AI-health response in this benchmark.

```powershell
python -m coheal dual-health --experiment artifacts/qmix-matra-stability --output artifacts/dual-health-smoke
python -m coheal dual-health --experiment artifacts/qmix-matra-stability --output artifacts/dual-health-held --seeds 7 19 31 --full
```

The command reuses the validation-selected Phase 09A QMIX agent and Phase 09B monitor. The smoke command evaluates four validation conditions; `--full` evaluates ten fixed held-out conditions per seed. A dedicated calibration split freezes difficulty references before either run. Standard QMIX, local operational response, AI-health response, full dual response, and an offline perfect-health-label comparator share each episode's action masks, authority, physical resources, and fault realization. Perfect health labels do not guarantee optimal recovery decisions. Additional arms disable one response component or use a simple two-consecutive-poor-decision monitor. The output directory contains `report.json`, `report.txt`, and complete dual and AI-only recovery traces.

Parameter damage deliberately makes a loaded role's output layer favor NOOP or route activation in separate cases; observation corruption and benign feature shift are separate interventions. The four deployable arms never receive those labels. The operational response uses only the role's observed operational field, known task status, and legal relay mask. The AI response uses completed-command acknowledgements and locally known task status; degraded roles may request a legal handoff, load a hash-verified clean alternative, use the deterministic fallback, or abstain. The oracle alone uses true AI fault labels. A legal action mask and simulated authority apply in every arm. The QMIX environment still computes its base local view from an instantaneous directed projection; its peer advertisements are delayed. MAR-F's delivered telemetry is not the QMIX observation source yet. These small synthetic runs are descriptive and do not establish statistical superiority.

### AI-policy health monitoring

```powershell
python -m coheal qmix-health --experiment artifacts/qmix-matra-stability --output artifacts/qmix-phase09b
```

This Phase 09B controlled validation loads the Phase 09A validation-selected capacity artifact, perturbs a loaded copy, and emits `report.json` plus a chronological `trace.txt`. The monitor consumes only supplied local observations, freshness, and verified decision outcomes; it never reads centralized simulator state. `HEALTHY`, `DEGRADED`, and `UNKNOWN` are independent of operational availability. Drift is diagnostic evidence only. Fallback decisions still pass the environment's local action mask, including dependency, feasibility, and simulated authority checks. The bundled cases and calibration fixture are synthetic and do not establish field detection rates.

### Fixed-scenario learning diagnostics

```powershell
python -m coheal qmix-diagnose --output artifacts/qmix-phase08e --episodes 256 --seeds 7 19 --interval 64 --imitation-updates 80 --held-design artifacts/qmix-phase08d/design.json --held-episodes 96
```

The command runs the original reward on three fixed cases and logs greedy local Q-values, masks, actions, and replay targets periodically. Omit `--imitation-updates` to skip the separate supervised capacity check. Omit `--held-design` to run only the fixed cases. The held-out check trains a fresh learner with the frozen design's training split and reward settings.

### Reconstruct a trained policy from a Recovery Seed

```powershell
python -m coheal qmix-reconstruct --experiment artifacts/qmix-matra-stability --design artifacts/qmix-phase08d/design.json --output artifacts/qmix-phase09a
```

This demonstration packages the validation-selected capacity checkpoint for seed 7 in S5 before the failure. It shows the authorized R1 replacement using the loaded network for local inference, both history strategies, and fail-closed rejection cases. The report lists the validation-selected checkpoints for all three seeds, policy loading and relay-action readiness, and separate mission restoration events. Use a fresh output directory.

### MATRA-informed QMIX stability experiment

```powershell
python -m coheal qmix-stability --design artifacts/qmix-phase08d/design.json --episodes 300 --ablation-episodes 64 --output artifacts/qmix-matra-stability
```

The default run uses 128 episodes. Set `--episodes 1200` for the full checkpoint schedule and use a fresh output directory. The command runs current CoHeal, MATRA-inspired training settings, and the same settings with larger GRU and mixer layers. One-factor checks use a shorter matched prefix. All runs use the original reward. The command saves configuration, checkpoints, replay and gradient logs, validation histories, policy-regression traces, and held-out evaluations of validation-selected models.

## Where to start with Codex

1. Open the **CoHeal/** folder as the workspace.
2. Read [`AGENTS.md`](AGENTS.md) and [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md).
3. Run the existing demo and tests **before editing**.
4. Begin with the **Phase 1** Codex prompt in [`docs/CODEX_START.md`](docs/CODEX_START.md).
5. Commit tested increments. Keep simulation results separate from implementation assumptions.

## Directory guide

| Path | Responsibility |
| --- | --- |
| `src/coheal/core/` | Domain model, directed communication, dependencies, action feasibility |
| `src/coheal/reconstruction/` | Authority abstraction and offline reconstruction evaluator |
| `src/coheal/placement/` | Minimal weighted scenario-coverage algorithms |
| `src/coheal/scenarios/` | Small deterministic examples |
| `src/coheal/simulation/` | Immutable recovery state, executable transitions, and bounded reachability |
| `src/coheal/learning/` | Cooperative environment, local observations and masks, validation policies |
| `src/coheal/adapters/ns3/` | Future ns-3 integration |
| `src/coheal/explainability/` | Future dependency traces / SHAP |
| `experiments/` | Scenario definitions and reproducible experiments (future) |
| `data/results/` | Ignored experiment output |
| `docs/` | Assumptions, phase plan, mapping to paper, Codex prompt |
| `tests/` | Unit and scenario regression tests |

## Scientific reproducibility

### Multi-Agent Redundancy (MAR) validation

Phase MAR-F controlled check:

```powershell
python -m coheal mar-f --experiment artifacts/qmix-matra-stability --output artifacts/mar-f
```

The command saves `report.json` and `report.txt` for four fixed design and ten held-out faults. Every active role and replacement selects from timestamped host reports delivered by the same directed, delayed message bus. Missing and stale reports remain unknown. Seed and flexible cold standby can each store a compatible deterministic controller, protect R1, and activate on eligible D2 or D5 under the same simulated permit. Their 4,096-byte modeled image, synthetic bandwidth (4,096 bytes/s), preparation, transfer, verification, installation, authorization, and first-decision delays match. The replacement selects its first task from packets delivered after activation. Transfer and execution are rechecked against actual state.

The separate QMIX profile loads the Phase 09A validation-selected checkpoint, verifies its artifact hash, and measures serialized bytes, process working-set change, model load, per-call CPU and wall time, and a synthetic heartbeat loop. It reports one-core utilization at declared decision rates. The architecture table retains separately labeled legacy synthetic active and standby CPU/energy assumptions. CPU time does not imply battery energy; radio, sensors, and operating-system standby overhead are unmeasured. No distinct Seed capability is demonstrated when flexible cold standby receives the same hosts, artifact, timing, and authorization.

For the bounded MAR-E search, run `python -m coheal mar-search --output artifacts/mar-e --sample-count 18 --seeds 7 19 31` with a fresh output directory. The command writes `report.json`, `evaluations.jsonl`, and `report.txt`. It enumerates 36 faults from modeled five-UAV nodes, links, resources, and role losses; samples a declared validation/held-out subset; and keeps the four design faults separate for placement. Three budget profiles constrain credits, storage, active/standby energy, CPU and coordination bytes independently. The search compares MAR, warm standby, optimized cold standby, one Seed, two distributed Seeds, two distributed cold instances, and a hybrid on the same task and fault model. It also checks conditional R1/R2 reconstruction from one dual-artifact Seed against a similarly provisioned cold host. All costs and probabilities remain synthetic assumptions.

The search does not explore transfer bandwidth, failure during bootstrap, repeated sequential faults, low-CPU execution dynamics, or a larger topology; these are listed in its report. The selected policy for each architecture is the same deterministic rule. Task reports still come from instantaneous projected snapshots rather than the message bus, so the report marks zero comparisons as fully rankable architectural evidence. Existing `qmix-reconstruct` remains the separate real PyTorch artifact mechanism check. No MAR-E result establishes a general superiority claim.

For the unified paired comparison run `python -m coheal architecture-compare` or add `--json` for full fault definitions and event traces. Ten arms share one five-UAV baseline and design/held-out fault family under three synthetic budget profiles. The post-fault horizon is ten seconds. The common deterministic rule has an explicitly assumed 4,096-byte image footprint in every arm. Actual trained QMIX image loading remains a separate `qmix-reconstruct` check, with its measured 580,418-byte Phase 09A image. CPU, active and standby energy, coordination bytes, recovery energy, and placement credits remain separate units.

This runner includes two- and three-task simultaneous faults. The four-active-role arm may schedule independent roles and relay providers in parallel. A timestamped synthetic message bus carries heartbeats and task telemetry with delay, loss, expiry and directed delivery; missing reports remain unknown. Active-role and post-activation replacement task choices use delivered reports. Actual policy-image installation is checked separately and failure probabilities remain assumptions. The original two-role QMIX environment and checkpoints are unchanged.

Run `python -m coheal mar-compare` for a text table or add `--json` for paired event traces. The new MAR simulator provisions independently hosted R3/R4 active roles before faults, selects random or dependency-aware placements within three separate budget caps, and evaluates them through the same typed dependency, authority, action, and mission timeline functions. The fixture uses synthetic credits, bytes, active energy, CPU utilization, and coordination traffic; these are separate dimensions, not a converted scalar cost. The current command does not yet include Seeds, conventional standby, or a hybrid arm in its paired MAR report; use `compare` for the existing Seed/standby baseline. The two commands' scenario families and control policies differ, so their outputs cannot establish a cost ranking between MAR and Seeds.

The current QMIX checkpoint and replay schema remain two-role only. Supporting more learning roles requires a role-count parameter in the observation/global-state encoders, action/role metadata, replay episode tensors, and mixer input dimension, followed by training and validation of new weights. MAR validation uses the shared deterministic simulator rule, not QMIX weights.

The planned experiments must separate: (i) recovery decision quality when the recovery plane is operational; (ii) recovery-plane survivability when agents/Seeds become unavailable; and (iii) resource-cost benefit under **assumed** scenario probabilities. For comparisons with QMIX, GDRR and MATRA, re-implement/adapt each method in the same environment and report any deviations from its publication.

See [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) for the staged roadmap.

### Phase 11A correlated-failure generalization

```powershell
python -m coheal correlated-resilience --output artifacts/correlated-resilience-phase11a
python -m coheal correlated-reachability artifacts/correlated-resilience-phase11a
```

The command generates independent 12-, 24-, and 48-UAV directed systems in diverse and shared-risk families. System identities, graph hashes, generator parameters, development-only placement scores, and all paired faults are saved before held-out interpretation. A common/individual Bernoulli mixture varies failure correlation while retaining each modeled component's configured marginal probability; a declared structural-stress stratum is reported separately. The same delayed local-report transport, action catalog, authority checks, timed executor, and mission weights apply across fixed-hardware and architecture-placement arms. Extra active agents, cold standby, and Seeds have separate synthetic cost vectors. Optimized MAR and the same-hardware CoHeal arm use the same local dependency-aware decision rule; cold and Seed variants use matched activation assumptions. Reports include system-level bootstrap intervals, complete event rows, negative cases, and SVG plots. These are synthetic model results, not measured failure rates or trained-QMIX performance.

The second command saves a bounded untimed search for the two-original-role hardware. It labels state and depth cutoffs inconclusive and does not substitute a reachability witness for timed mission restoration.
