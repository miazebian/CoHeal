# Codex Instructions — CoHeal Research Repository

**Project goal:** Reproducibly implement and evaluate CoHeal's proposed research claims, not merely demonstrate that a program runs.

## Must preserve

1. Distinguish an **operational UAV/agent** from an **agent able to execute a particular recovery action**.
2. Model the direction of communication links and explicit required functions. An unavailable dependency can isolate an agent even while its host is alive.
3. Recovery Seeds are lightweight bootstrap mechanisms, **not always-on full QMIX recovery agents**.
4. Distinguish: Seed ready -> bootstrap feasible -> authorized replacement -> operational replacement -> feasible critical action -> actual mission restoration. Never collapse these into a single boolean.
5. **Heartbeat timeout implies suspicion only**. Lack of contact is not proof the original recovery agent failed. The Seed itself may be partitioned.
6. Recovery control requires **enforceable exclusive authority for the same logical role**. Existing `AuthorityPermits` is injected oracle data for tests, **not a real distributed protocol**.
7. For QMIX, use centralized training and decentralized execution; the mixing network cannot be a mandatory online controller. Feasibility masks must be available locally at execution.
8. Track failed and unrecoverable scenarios, never silently drop them when measuring recovery times or success.
9. Never fabricate failure probabilities, simulator performance, baseline results, or citations.
10. Implement and test one increment at a time. Update docs and tests alongside each change.

## Engineering preferences

- Python 3.11+ and a small, readable package under `src/coheal/`.
- No unnecessary framework/dependency in the offline prototype.
- Add focused `unittest` tests for new behavior. Run `python -m unittest discover -s tests -v`.
- Keep core logic pure and deterministic; inject time, authority, randomness, and network measurements.
- Use descriptive types, explicit input validation, and no silent fallback from unknown to healthy.
- Preserve clear distinction between modeled ground truth (simulator) and locally observable knowledge.
- Prefer small reviewable commits over large speculative refactors.

## Suggested first task

Follow `docs/CODEX_START.md`, phase 1. Do **not** start ns-3 or training QMIX before the offline dependency and reconstruction invariants are tested.
