# Mapping from CoHeal Methodology to Implementation

| Paper concept | First prototype | Later full implementation |
| --- | --- | --- |
| III.B: directed `G_C(t)`, `rho_ij` | `core/network.py` directed BFS & link thresholds | measured ns-3 traces / time varying observations |
| III.C: typed `G_D(t)` and `h_i^op` | Typed edges and AND-of-OR availability for roles and Seeds in `core/dependencies.py` | richer resource feasibility predicates |
| III.D: operational vs AI-health | `learning/health.py`: independent operational and AI-health enums, verified-outcome window, difficulty references, freshness/coverage, drift diagnostic, hysteresis, and controlled local response | calibrated larger scenario families and field telemetry |
| III.E: Equations (12)-(17) | Immediate feasibility in `core/feasibility.py` and finite recovery-sequence analysis in `simulation/search.py` | Larger action spaces and dynamic mission models |
| III.F: `B_sh^F`, `A_sh^F`, ARS | `reconstruction/evaluate.py` with explicitly injected authority | actual state transfer, authorization mechanism & action execution |
| III.G: min cost Seed placement | Scenario-derived ARS in `placement/survivability.py` and exact/greedy weighted set cover in `placement/coverage.py` | ILP and scaling |
| III.H: S5 reconstructs R1 | Directed reports, independent Seed availability, and simulated replacement followed by relay configuration | Local failure suspicion, real authority handoff, and distributed recovery |
| III.I: QMIX | Cooperative environment, local masks, shared recurrent utilities and centralized monotonic Double-Q training | Larger and calibrated training runs |
| III.J: explanations | **not implemented** | dependency traces and SHAP action preference |
| III.K: evaluation | `python -m coheal demo` sanity check ONLY | controlled paired comparisons, cost analysis, training |

**Deliberate simplifications:** This starter is an oracle-access offline feasibility evaluator. It must not be interpreted as a distributed multi-agent controller.

## III.D dual health and monitoring

Phase 10A's `scenarios/dual_health_experiment.py` uses the frozen validation-selected inference artifact, `PolicyHealthMonitor`, local QMIX `LocalController`, the existing two-role environment and its feasibility masks. All deployable arms receive only role-local observations, masks, recurrent state, and sanitized acknowledgements of their own completed or rejected commands. Simulator truth is read after each step for offline mission scoring and the explicitly labeled oracle arm. Operational response requires locally observed `operational=1`, known pending task status and a legal relay command; it never infers remote failure from silence. AI response is driven by the monitor's independent `HEALTHY`, `DEGRADED`, or `UNKNOWN` state. A legal handoff may precede a hash-verified clean policy alternative, a deterministic rule fallback, or NOOP. Unavailable or unauthorized actions remain masked in every arm.

Calibration replays a dedicated clean split and freezes difficulty-score and observation references before validation or held-out evaluation. Delayed command acknowledgements are scored against the issuing decision's local observation. Only learned-controller decisions update that controller's AI-health monitor; fallback and operational override outcomes are evaluated separately. The controlled interventions separately label output-layer damage, observation corruption, telemetry loss, ordinary difficulty and benign feature shift; those labels are withheld from deployable controllers. The oracle arm alone receives labels. The underlying environment's `learning/observation.py` still builds an instantaneous directed local projection; delayed peer advertisements are the only delivered QMIX feature. This is an explicit information-model limitation, not a claim of full MAR-F transport parity.

MAR comparison uses `simulation/mar.py` and `scenarios/mar_demo.py`. Each extra active role is a `RecoveryRole` with its own host and required functions; `SimulationState` retains separate instance authority and role ownership. The deterministic script checks the same immediate action preconditions for all provisioned roles. `place_agents` freezes design coverage before held-out faults under placement, storage, and energy caps. Active policy storage, energy, CPU, and communication remain separate synthetic ledgers. The QMIX environment remains fixed at two roles pending a versioned schema change.

The paired `scenarios/architecture_demo.py` runner provisions MAR, Seeds and standby on a common baseline. It freezes design-only placements, replays the same fault objects, and uses existing action feasibility, reconstruction, failover and mission-timeline functions. Its deterministic controller footprint is an assumed 4,096 bytes in every arm; the actual 580,418-byte Phase 09A QMIX artifact is verified separately. `simulation/messages.py` delivers timestamped heartbeat packets with delay, loss and expiry; absent packets yield unknown status, not authority. Active actions use the local projected feasibility view. Replacement follow-ups are predeclared attempts after a delivered suspicion and simulated permit. The report still lacks delivered task advertisements for every role and policy-transfer timing. Pareto comparisons keep resource dimensions distinct.

MAR-E removes prospective simulator feasibility probes from replacement action selection: on a missing report and explicit simulated permit, a predeclared activation and ordered follow-up commands are attempted. The simulator checks each command at its scheduled start/completion. `scenarios/mar_search.py` enumerates the small modeled failure universe, freezes placements on design faults, and stores validation and held-out rows including budget-infeasible arms. It labels all outcome contrasts diagnostic because active task reports still use instantaneous projected snapshots rather than timed delivered messages. Cold standby uses preloaded deterministic policy storage and the same three-second startup profile as Seed bootstrap. The conditional dual-role probe accounts for two artifact images and checks R1 and R2 separately; simultaneous dual-role hosting is not modeled.

MAR-F's `simulation/delivered_observation.py` publishes host-local node, outgoing-link, resource, budget, role, and hosted-task telemetry. `MessageBus` applies the same delay, drop, expiry and directed delivery to every role. `delivered_view` reconstructs a conservative decision view from pre-fault configuration and delivered packets; absent reports do not assert a confirmed remote failure. `mar_script` accepts these views, while `apply_action` and timeline completion use actual state. `ActivationStages` charges equal Seed and cold preparation, optional remote image transfer, verification, installation, authorization and first-decision delays. At first decision, the replacement receives a new delivered view. `ActivateStandby(host=...)` allows a cold vault to activate on another eligible host; its storage dependency stays with the vault, while the activated logical role inherits the original role's operational dependencies. The same simulated authority permit applies. In the controlled same-host cases, Seed and cold outcomes match; no unique Seed operation is modeled. `scenarios/mar_resource_profile.py` measures the actual Phase 09A artifact and local CPU/RSS, separately from the 4,096-byte deterministic comparison image and legacy synthetic CPU/energy costs.

Operational health describes whether the role process and its infrastructure can operate. AI health describes evidence about decision quality. No mapping exists from one enum to the other. For verified, fresh window entries, code computes a bounded observable decision score from completion/progress once, rejected or unnecessary actions, and accessible energy/communication costs. It compares each entry with the frozen known-good mean for the same configured difficulty class. Missing difficulty references, too few verified outcomes, stale observations, or inadequate coverage produce `UNKNOWN`.

The drift indicator is the mean root-mean-square standardized distance from the corresponding reference observation distribution. Crossing its threshold adds diagnostic evidence but cannot itself select `DEGRADED`. Degradation additionally requires verified performance below the difficulty-adjusted reference margin and configured consecutive assessments. `HealthAwareController` changes policy only in an explicit response mode and validates the action against the role's existing local mask. Reconstruction reports artifact integrity separately and initializes behavioral health and monitor history as unknown/fresh.

## III.C availability

```text
h_op(i, t) = available(host(i), t)
             AND (AND over required functions f of i
                  (OR over alternatives a for f of feasible(i, a, t)))
```

- `RecoveryRole` and `RecoverySeed` expose their outgoing edges via `relationships`. Edge endpoints are `EntityRef` values with separate kinds for UAVs, recovery agents, Seeds, and infrastructure. UAV and infrastructure state live in `NetworkSnapshot`.
- `hosted_on` checks whether the host UAV is operational. `depends_on` edges are grouped by required function. A UAV alternative requires a directed path from the entity host to the target UAV. An infrastructure alternative requires the resource to be up and its UAV host to be reachable along such a path. A function with zero alternatives is infeasible. An entity with zero required functions only needs its host.
- `responsible_for_recovery_of` and `can_bootstrap` describe responsibility and intended bootstrap capability. The evaluator uses them as graph metadata. A bootstrap edge carries neither a technical feasibility result nor a simulated permit.
- Legacy communication targets each become a mandatory function with one UAV alternative. In the example, R1 and S5 both depend on mission state at D1. R1 also needs a command channel and S5 needs its own storage at D5.
- `operationally_available` uses simulator ground truth. `observe_operational_availability` assumes a host status reporter and returns `None` when its report cannot reach the observer. A reported unavailable status describes operational availability and does not establish physical failure. Neither an observation nor an oracle availability result grants authority.

## III.E immediate feasibility

| Equation | Code and meaning |
| --- | --- |
| (12) `F_iℓa = h_i^op · κ_iℓa · χ_iℓa · υ_iℓa · ψ_ℓa` | `evaluate_action` records checks for III.C operational status, agent capability, directed communication and requested physical access, sufficient resources (such as energy), and named action prerequisites. Each factor requires every check in its group to pass. A group with zero requirements passes. |
| (13) `z_iℓ = max_a F_iℓa` | `AssignmentFeasibility.feasible` takes the maximum over candidate actions, with zero for an empty set. |
| (14) `I_iℓ = β_iℓ(1 - z_iℓ)` | `AssignmentFeasibility.infeasible_assignment` uses membership in `RecoveryTask.responsible_role_ids` for β. It is one only for an assigned pair with zero feasible actions. |
| (15) `z_ℓ = max_i z_iℓ` | `TaskFeasibility.feasible` considers all configured roles, including currently unassigned roles, and defaults to zero. This identifies potential alternative executors. |

`RecoveryTask.target` identifies the UAV or infrastructure under recovery. A separate `RecoveryAction.command_target` identifies the recipient of a command. Restoring a failed target can therefore require communications with a different, operational UAV. The five-UAV dispatch action models only this immediate command. It does not model the physical repair.

`ActionFeasibility.blockers` lists every unmet or unknown check. Missing evidence yields `unknown` and makes the action non-executable. An explicitly supplied negative result or a failed check against the complete offline snapshot yields `confirmed_unsatisfied`. In observer mode, the III.C role status report must reach the observer and directed access requires separate path evidence. Missing reports do not establish failure. Capability inventories, resource balances, physical access, and task prerequisite facts are injected with `FeasibilityEvidence`.

Assignment blockage describes the current snapshot. Immediate feasibility confers no authorization.

## III.F reconstruction

`evaluate_reconstruction` reports Seed readiness and Seed operational availability independently. Technical bootstrap additionally requires an operational, recovery-capable replacement host, a directed Seed-to-host route, and both software image and state. The existing `bootstrap_feasible` property represents authorized bootstrap and requires an explicit simulated permit. The evaluator checks prospective replacement availability using the role's dependencies on the candidate host. An actionable candidate also needs a feasible critical action. The evaluator performs no activation or mission restoration.

## III.E and III.H executable recovery

`SimulationState` holds an immutable snapshot of the active network and supplied physical links, permanent UAV losses, one current instance per logical role, independent Seeds, tasks and their assignments, service providers, capabilities and budgets, and simulated authority. A critical communication service is up when its configured provider is reachable from the service source and can reach the destination over directed active links. The provider can change while the original UAV remains permanently down.

| Transition | Preconditions and effects |
| --- | --- |
| `AssignRelay` | An authorized, operational, assigned instance must pass the task's III.E checks and reach the surviving relay provider. The provider needs relay capability and sufficient energy. The action changes the provider, enables supplied physical links incident to it, and debits its energy. |
| `ActivateRoute` | An authorized, operational instance must reach the controller. Each added directed link must be physically modeled, incident to that controller, have live endpoints, and pass link thresholds. The action enables those links. |
| `ReassignTask` | An authorized, operational issuer must reach an authorized, operational receiving role. The action transfers the task assignment to that role. |
| `Reconstruct` | A Seed configured for the role must meet technical bootstrap checks and have an injected role/host permit. The transition atomically replaces the logical role's current instance and command owner. A retired instance ID cannot be reused within the simulation. Replacement availability is evaluated separately after activation. |
| `Noop` | Leaves the state unchanged. |

Relay configuration debits provider energy. Bootstrap optionally debits replacement-host energy. Failed actions leave the source snapshot intact. Each event reports its reason, any blockers, and post-action service state, role and Seed availability, and immediate task feasibility. Bootstrap approval never follows from a missing report. The authority transfer is an atomic simulator operation with injected permission.

## Equations (16)-(17) recovery reachability

`search_recovery` keeps the initial blocked set `B` fixed. By default it contains down critical services with no immediately executable assigned relay transition that restores them. Callers can supply their own set of initially down tasks. A witness achieves Gamma(B, x_t) = 1 when its effects restore **at least one** member of B. A change in assignment or action feasibility alone does not satisfy the goal.

The search uses BFS in action-ID order, applying only successful transitions and deduplicating canonical immutable state signatures. It returns a shortest witness within the explored model and counts states removed from the queue, including the goal when found. An unchanged NOOP creates no new state.

- `RECOVERABLE` has a witness and Gamma = 1.
- `DEADLOCK` means the complete finite catalog was exhausted without a witness, unexamined successor, or unresolved transition. Gamma = 0 for that model.
- `INCONCLUSIVE` leaves Gamma undefined when depth or state count omits a novel state, a potentially executable transition depends on unknown evidence, or the caller declares the action catalog incomplete.
- `NO_BLOCKED_TASKS` leaves Gamma undefined for an empty B.

The model takes a fixed action catalog, static physical topology, and injected facts. It does not discover new actions or reason about mobility, timed events, or changing authority. It is an offline diagnostic, and a dependency cycle by itself establishes no deadlock.

## III.F and III.G scenario coverage and placement

`FailureScenario` lists explicit simultaneous effects. `apply_failure` starts from the common baseline for every scenario. UAV destruction is permanent. A failed directed link is removed from both active and physical links for that scenario. A failed service clears its provider and can be restored through reconfiguration. Resource loss, incumbent process loss, and withdrawal of simulated bootstrap authority are separate effects.

- `B_sh^F` is the success of the existing simulator's `Reconstruct` transition on a disposable copy. It checks Seed readiness and operational dependencies, surviving compatible host, directed bootstrap access, image/state, injected permission, and the configured bootstrap energy charge. Unknown budget evidence fails closed.
- `A_sh^F` uses the immediate post-bootstrap state. It requires an operational replacement, exclusive simulated authority, and at least one executable configured critical relay action for a pending task assigned to the lost role. Checking the action uses Section III.E and the simulator's provider, link, and resource preconditions. The evaluator discards its effects.
- `alpha_sF = max_h A_sh^F` and `ARS(F,S) = max_{s in S} alpha_sF` use zero for empty maxima. Each pair is an independent alternative. When multiple roles are configured, any one eligible replacement can witness the scenario-level obligation. There is no per-role coverage requirement or simultaneous activation claim.
- A scenario enters the set-cover obligation when an unavailable or unauthorized incumbent has an assigned critical service that is down. Other scenarios report `no_reconstruction_required`. Exact and greedy solvers select a single deployment across the full obligation set using finite positive costs. Infeasible reports distinguish obligations uncovered by the absent solution from scenarios uncoverable by the entire catalog.
- The optional demonstration search runs separately for a positive witness pair with a restricted follow-up catalog. ARS measures immediate actionable survivability. Mission restoration depends on the sequence and the search model.

## Time-aware mission evaluation

`simulation/timeline.py` runs a supplied script with time in seconds. At a shared timestamp, failures run first, then completions, then starts, with input order breaking ties within each phase. Mission termination follows events at the horizon. A successful start reserves the affected logical roles without changing the simulation state or budgets. A failure that invalidates an in-flight action interrupts it. Completions revalidate authority, directed access, target state, and resources before committing effects. Different roles can overlap, with shared resources rechecked in completion order.

Durations are synthetic. Relay reassignment and service configuration have separate durations that add to one atomic transition. Bootstrap, route activation, task reassignment, and NOOP each have their own duration. A command still in progress at the horizon leaves its effects unapplied.

A communication service uses the existing directed `SimulationState.service_up` predicate. A service can independently require named, operational infrastructure resources on live hosts. At each timestamp after all events, the executor computes binary availability for each service and `M(t) = sum(w_j * v_j(t)) / sum(w_j)`. It computes `L_M` by summing `(1 - M(t)) * interval_seconds` over the entire failure-time-to-horizon window. Missing recovery contributes loss through the endpoint.

The report measures the first actionable time for a current, authorized instance against the configured critical-action catalog. Service times measure the first observed availability at or after the fault, with zero for services already up and null for services never seen up. The first time all services are up is reported separately. Final outages are reported even when a service restored earlier. Bootstrap completion and service restoration are distinct events.

Standby software and state are measured in bytes, standby and runtime energy in synthetic energy units, and modeled communication overhead in bytes. Runtime energy comes from committed budget deltas. Configured start bytes are charged when an action begins and survive interruption. Completion bytes are charged only on success. Placement uses its own cost credits.

## Recovery-plane comparison

`ActivateStandby` checks a pre-provisioned full instance, a recovery-capable host, typed operational dependencies including synchronization, injected authority, and failover energy. It replaces the active instance and transfers the simulated command owner at completion. The Seed mechanism uses the existing `Reconstruct` transition. Both acquire the same logical-role reservation in the timeline and retain completion-time revalidation.

`simulation/failover.py` uses a common one-step rule for all architectures. It first looks for a feasible command by a current authorized role. For a pending task with a missing or negative report at the configured suspicion delay, it attempts a provisioned replacement under simulated authority, then applies the same command-selection rule. Suspicion is recorded independently from activation. The comparison generates scripts from the paired post-fault snapshot with the same modeled ground-truth feasibility checks for every mechanism. It does not model decentralized sensing, authority exchange, dynamic retries, or future failure prediction.

The placement selector enumerates feasible deployments under the shared credit, storage, and standby-energy caps. It maximizes design coverage and then minimizes credits for the optimized Seed and matched standby configurations. Random Seeds use seeded shuffled first-fit within the same caps. The conventional single-standby configuration uses the same design evidence with a one-instance restriction. The held-out set does not determine placement. Reported Seed ARS and analogous actionable replacement coverage are immediate diagnostics, separate from timed mission restoration.

## III.I cooperative environment

`RecoveryEnvironment` has stable R1 and R2 slots for the two recovery swarms. `reset` and `get_observations` return a numeric row for each role. `get_available_actions` returns four Boolean entries in NOOP, route, relay, task transfer order. `step` accepts both action indices and returns next observations, shared reward, horizon termination, and next masks. `get_global_state` is reserved for training and diagnostics and includes the authoritative snapshot, pending work, and scheduled events. The policy examples accept only one role's row and mask.

Rows follow `observation_fields`. A binary field uses 0 for a known negative and 1 for a known positive, and missing values use -1. Energy estimates are clipped at four synthetic units, and last-heard ages are divided by episode horizon. AI-health is an optional local instance score in [0,1]. A Seed replacement resets the local reporter history and gets an unknown AI-health score unless supplied for that instance.

The synthetic telemetry contract assumes instantaneous per-decision reports from live hosts with a directed path back to the observer. Reporters publish outgoing links, their physical link advertisements and inventories, and their role status. Only edges with both reporters visible enter the projected graph. Task source controllers publish task status, assignments, and named prerequisites. Own host identity, process status, command credential, and reservations are local inputs. Unreceived status remains unknown even if the simulator confirms a failure. The local mask uses the dependency model and probes existing action feasibility on that projected evidence. It may hide feasible actions when evidence is missing. A masked action therefore conveys no confirmed failure.

Agents decide jointly every second. NOOP is always available. R1 wins same-tick conflicts by stable role order. In-flight operations reserve affected roles, tasks, and links. Faults precede completions at the same timestamp, and authoritative transitions recheck feasibility before committing. Seed attempts are exogenous scheduled events using simulated permits. They never add an agent slot. Episodes run to the fixed horizon, including unresolved outages.

The shared reward sums six configurable weighted components with unit defaults. Mission and essential-link terms are end-minus-start changes in weighted mission availability and in the fraction of designated directed links that are active and usable. Verified restoration is the number of distinct services that transition up on a successful completion in the step, divided by the service count. The cost terms are negative completed energy divided by 2 and completed communication bytes divided by 128. Conflicting or rejected actions contribute -0.5 each. Ordinary completions account for 32 synthetic bytes. Reset-time faults are part of the initial state, and later faults affect the step deltas. Mission loss is integrated independently over piecewise-constant intervals for the full episode.

### QMIX learner and execution

`qmix_networks.py` shares a linear encoder, GRU cell, and action-value head across R1 and R2. Local inputs are the numeric observation, one-hot logical role, optional one-hot previous action, and local recurrent memory. Weight sharing reduces the number of parameters while allowing role-specific behavior. Exploration samples from legal actions. Greedy evaluation masks before argmax, including NOOP-only rows. Joint actions still go through the environment's conflict and completion checks.

The mixer takes selected role utilities and the centralized numeric encoding in `qmix_runner.py`. Its state-conditioned hypernetworks generate nonnegative weights through absolute value. The monotone ELU layer preserves nonnegative derivatives with respect to role utilities. Global features include actual connectivity, task/provider status, inventories, authority, instance hosts, and in-flight work. They never enter the local controller.

`replay.py` stores T+1 frames for T transitions, including local and global features, masks, role memory reset flags, actions, rewards, elapsed time, terminal and truncation flags. Batches pad with NOOP-only rows and exclude padded losses. Each unroll starts with zero hidden state. The simulator exposes the role's own instance ID as a local lifecycle signal. Replay and execution both clear memory and previous action when that ID changes. A later authorized handoff can load the agent weights and pass local memory and the previous action through `LocalController.restore_instance`. This mechanism makes no assumption about policy health or AI drift.

The training target uses online masked next-action selection and target-network utility evaluation and mixing. The Huber TD objective applies discount `gamma ** (elapsed_seconds / reference_interval)`. One decision interval is currently one second, even when commands last several seconds. Genuine terminal transitions suppress bootstrapping. The current environment's fixed horizon is treated as time-limit truncation and retains its final frame for bootstrapping. Adam updates both online networks, clips their joint gradient norm, and periodically hard-copies both targets.

The optional outage-aware reward adds `-w_outage * integral_step(1 - M(t)) dt`, using the same exact piecewise-constant accumulator as mission loss. The component measures time spent in outage and adds no restoration event bonus. Zero weight preserves the original reward. Faults and command completions may occur between decisions. Their exact event times affect outage accounting and restoration timing, while the TD discount uses the elapsed interval between decision frames.

Generated scenarios keep the public physical-link and action schemas fixed while varying active initial routes, role dependencies, directed faults, relay budgets, assignments, Seed requirements, and durations. Case labels and reachability classification are diagnostic metadata. They are absent from local policy inputs. Greedy diagnostics record local rows, masks, Q-values and decisions alongside centralized outcomes, after actions have been chosen.

In the opt-in priced-route cases, R1 can activate the direct D4→D5 link in 0.5 seconds for one D5 energy unit and 64 bytes. R2 can activate D2→D5 over the existing D4→D2 path in 2–3 seconds for zero D5 energy units and 16 bytes. Relay assignment still requires a reachable D5 and one D5 energy unit. The route debit commits only on successful completion, using the same feasibility and resource checks at selection and execution. In the one-unit case, the fast route leaves no relay energy, even if the slow route is subsequently activated. The rule and random policies retain their existing local action rules. A separate scripted witness verifies that the scarce case is recoverable.

The priced-route option leaves observations at the Phase 08 width. Local inventory reports and link observations are available where delivered. Explicit action prices and durations, simulator reservations of other roles, and scenario metadata are omitted from policy inputs. The benchmark therefore includes partial information about current action consequences.

### Phase 08D resource-aware rows

The optional schema extends the 34-field reference row by 23 fields. Each of the three non-NOOP actions has an own quote containing configured energy, duration, and byte cost plus an applicable observed budget and a budget-known bit. These estimates are clipped to [0,1] using 4 energy units, 8 seconds, and 128 bytes. Unknown numeric evidence is -1. The own quote uses current local telemetry and preloaded action parameters. Existing per-node report ages indicate freshness of this telemetry. Actions without a charged account have an unknown applicable budget.

The peer-route block contains the advertised quote, advertised availability, a valid bit and age since send divided by expiry. Reports are sent at decisions by enabled, authorized instances and require directed sender-to-receiver reachability at send and delivery. A changed process identity invalidates packets in flight. Received reports may remain stale until expiry and are never used to relax a hard feasibility mask. The default delay is one second, expiry three seconds, charge 12 bytes per send, and no independent packet drops. A configurable deterministic drop interval charges attempted transmissions even when they are lost.

Static action quotes are model parameters, not measurements. Remote payloads are limited to the sender's local estimate, and no global inventory, remote role state, or counterfactual outcomes are inserted in a local row. The modeled instantaneous telemetry used by the legacy feasibility masks remains in place. A resource rule for the benchmark protects the shared D5 relay-energy account using the local quote. The learned policy still decides whether to pay for a feasible route. The GRU and mixer are unchanged apart from the wider input layer. Checkpoints record the schema and will reject a requested incompatible representation.

### Phase 08E replay audit

The action at decision t indexes the recurrent utility from observation t. The online network selects the masked next actions from t+1, and target networks evaluate them. The replay reward comes from events occurring in the current decision interval. For example, a command started at 1 s and completed at 4 s produces its restoration reward in [3,4], even if the joint action submitted at 3 s is NOOP. The initiating action receives credit through the bootstrapped sequence. A completion-time rejection likewise belongs to the interval in which it occurs.

The diagnostic one-step case explicitly treats its horizon as terminal and suppresses bootstrapping. The ordinary simulator wrapper still treats the horizon as truncation and keeps the final observation for bootstrapping. That is a continuing-task approximation at the mission horizon. The audit checks elapsed-time discount and does not test alternative termination objectives. A supervised mode fits the same recurrent agent to local masked demonstrations without the mixer or TD updates. Its results measure representational capacity on fixed trajectories.

### Stability configurations

`qmix.py` supplies the current defaults and optionally uses MSE, Polyak target updates after every optimizer step, and multiplicative epsilon by episode. The matched experiment retains Adam, one-second time-aware gamma 0.99, padded whole-episode replay with loss masking, masked Double-Q, a four-episode batch, and 128 retained episodes in every arm. Current CoHeal uses learning rate 0.001, Huber loss, hard target copies every ten updates, and linear epsilon from 1 to 0.05 over 48 episodes. The inspired training preset uses 0.0001, MSE, tau 0.05, and epsilon `max(0.05, 0.996 ** episode_index)`. The capacity preset raises the GRU from 32 to 128 and mixer from 16 to 64. All retain the 32-unit hypernetwork and role IDs. No DAN is used.

Four-episode batches and the 128-episode buffer are deliberate controls for the fixed recurrent benchmark. Reported million-entry replay and batch size 64 are not carried over, and an entry in the reference setup need not correspond to a complete CoHeal episode. The comparison uses the settings supplied for the [MATRA paper](https://doi.org/10.1016/j.cie.2026.112177), with no assumption about undocumented implementations.

### Phase 09A actual Seed policy reconstruction

`RecoveryPolicyArtifact` format 1 contains JSON metadata, base64-encoded PyTorch agent weights, and SHA-256 over canonical metadata plus the raw weight bytes. Metadata includes a policy version, architecture ID, GRU and source mixer widths, previous-action setting, ordered observation fields, action and role order, and normalization ID. The expected metadata and deployment observation schema are checked independently of the Seed image. The loader uses CPU `weights_only` deserialization and strictly validates tensor keys, shapes, dtypes, and finite values. SHA-256 detects accidental corruption. Artifact authenticity and distribution are outside the model.

Each Seed vault independently holds its serialized image, optional history, a byte capacity, and an optional local storage dependency. Timed completion first checks authority and the existing reconstruction prerequisites, then verifies and loads the Seed-local image. The prospective role and authority change commits only once both succeed. The execution loop switches to the installed local controller, with R1 and R2 retaining separate recurrent memory. It takes local observations and masks. The mixer, optimizer, replay, and training state are omitted from the inference artifact.

`RESET_HISTORY` starts a fresh GRU memory and previous-action sentinel. `RESTORE_HISTORY` checks a separate history hash, artifact digest, logical role, age, previous action, hidden shape, and a matching context for the target host, topology, inventories, and tasks. An absent or incompatible history rejects the requested restoration. Switching to reset requires an explicit strategy choice. Context equality is a conservative simulator check with limited scope. It does not establish that copied memory is beneficial or current in a real deployment.

The trace records `bootstrap_preflight`, `policy_bootstrap`, `reconstructed`, and later command completion. The artifact and history consume serialized bytes in the vault and replacement slot. A co-located copy uses zero network bytes. A remote copy charges its payload once in place of the placeholder reconstruction traffic charge. The bootstrap energy debit and duration follow the existing simulator. Failed installation commits no activation, energy debit, or completed-transfer charge.
# Phase 10B delivered AI-health evidence

The Phase 10B evaluation adapter calls existing dependency and feasibility masks, then delivers timestamped local resource reports through `MessageBus`. Unknown fields retain the unknown sentinel; directed reachability controls delivery. Completion and rejection events become role-local sanitized acknowledgements after message delay. Central simulator state is used by transport and offline scoring, outside local controller inputs. A separate health bus carries each role's local monitor state and observed operational bit to its peer. The response rule abstains if local task status is unknown or the role is unavailable, and permits delegation only with a legal local mask and a delivered healthy peer report. Direct tensor comparison to the verified local checkpoint supports a narrow parameter-integrity diagnosis; ambiguous NOOP or failed outcomes alone do not establish AI damage. This evaluation extension does not alter QMIX training inputs or weights.

## Phase 10C offline opportunity mapping

The audit reads the same five-UAV `RecoveryEnvironment` snapshots used for offline diagnostics and binds its finite action catalog to the post-fault state for `search_recovery`. A physical witness establishes modeled action reachability only; the timed environment must still validate local masks, authority, delays, and resource debits. Controlled branches replay the original joint-action prefix, change one legal action, and hold the suffix fixed. A separate timed schedule checks whether an untimed witness can be executed after delayed observation delivery. The oracle audit never enters the decentralized controller forward pass.

## Phase 11A generated recovery-plane model

`scenarios/correlated_resilience.py` instantiates `NetworkSnapshot`, typed `RecoveryRole` required functions, `RecoveryTask` actions, `SimulationState`, and shared `FailureScenario` objects for 12/24/48 UAVs. Directed reachability and AND-over-functions/OR-over-alternatives availability use the existing core evaluator. Candidate actions retain capability, communication, resource and prerequisite checks. `publish_local_reports` delivers only to configured recovery hosts in this experiment; missing remote evidence stays unknown. `run_timeline` integrates weighted mission outage over exact action and failure times. Offline placement scoring uses only development instances. No global state enters a deployable decision rule.

