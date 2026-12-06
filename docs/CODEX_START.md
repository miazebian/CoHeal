# First Codex Prompt

Open this folder as your repository, read `AGENTS.md`, `README.md`, `docs/MODEL_MAPPING.md`, and `docs/IMPLEMENTATION_PLAN.md`, then run `python -m coheal demo --json` and `python -m unittest discover -s tests -v`.

**First task (Phase 1, increment 1):** Extend the current operational-dependency model from a single list of required communication targets to a typed model supporting multiple operational requirements. Each requirement must be satisfied by at least one alternative configuration (AND over requirements, OR over alternatives), following CoHeal III.C, while preserving existing demo results and tests. Design dependency evaluation for hosts, communication, compute and energy without introducing ns-3 or ML. Keep connectivity directed and use thresholded links. Provide a deterministic test in which a relay failure isolates R1 but not S5, plus a test where the Seed itself loses a required dependency while R1 remains operational. Ensure evaluations distinguish simulator ground truth from observations the Seed could actually know. Update docs and report the tests executed. Do not change authority-gating semantics.

Work in small commits and do not claim experiments until real measurements are implemented.
