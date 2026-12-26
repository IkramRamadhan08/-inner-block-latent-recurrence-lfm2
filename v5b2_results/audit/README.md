# Audit: invalid checkpoint-selection run (do NOT cite)

The JSONs in this folder come from the first `v5b2-multiseed-n500-seed42-gpu` run,
which hardcoded `BEST_STEP=200` for all seeds. For seed42, the n100 selection-fix
recipe selects **`step0400`**, not `step0200` (see `../hard10_loop_v5b2_4k_t4b_seed42_selfix_summary.json`).

Consequences observed in `seed42_step0200_n500_noloop.json`:
- `acc = 0.018`, `avg_tokens = 0.3`, 971/1000 predictions empty (immediate EOS).

This is a checkpoint-selection artifact, **not** a valid `noloop` result for seed42.
The paired `full` result (`0.561`) is also from `step0200` and therefore cannot be
paired with a `step0400` `noloop` without breaking the apple-to-apple protocol.

These files are kept solely for auditability. The corrected seed42 run uses
`BEST_STEP=400` and will be reported in the main `v5b2_results/` folder.
