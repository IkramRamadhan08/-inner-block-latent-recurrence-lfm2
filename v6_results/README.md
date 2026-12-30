# v6 Results (experimental, not part of v5b2 canonical release)

This folder holds **v6** experiment outputs (adaptive halting + gated residual state).
These results are **separate** from the frozen v5b2 canonical evidence in `../v5b2_results/` and from the Zenodo v3 release.

## Rules
- One factor per experiment; log config/seed/checkpoint/split.
- Never tune on `HARD_TEST` (`prosqa_test.json`). Tuning/selection uses `HARD_VALID` / `HARD_TRAIN`.
- Node probe (`node_acc`) is diagnostic only, never a gate.
- Gold-answer NLL is diagnostic only, never a test-time halting signal.
- Do not overwrite v5b2 artifacts or bump Zenodo DOI until v6 has confirmed results.

## Naming
- `v6_halting_<signal>_<seed>_n100.json` / `_n500.json`
- `v6_gate_<variant>_<seed>_n100.json` / `_n500.json`
- `v6_combined_<...>.json`

Each JSON should follow the log template in `C:\Users\WINDOWS 10\.opencode\plan\v6-adaptive-halting-residual-gate-plan.md` (section 6).
