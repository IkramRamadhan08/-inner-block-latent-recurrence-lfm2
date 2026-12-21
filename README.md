# Inner-Block Latent Recurrence on LFM2-350M (Hard 10-Hop ProsQA)

Small mechanistic case study: inner-block latent recurrence on **LFM2-350M** improves hard 10-hop ProsQA causally (n100 + n500), with ablations showing the loop is used; a linear node-level probe remains at chance.

> Status: technical report / small mechanistic case study (not peer-reviewed, not SOTA). 1 task, 1 model, 1 setup.

## Main result (causal ablation)

| Condition | n100 acc (200 rows) | n500 acc (1000 rows) |
|---|---:|---:|
| `full` (loop k=10, layers 8-15) | **0.615** | **0.601** |
| `noloop` (single pass) | 0.415 | 0.380 |
| `zero` (loop state zeroed) | 0.000 | 0.000 |
| direct baseline (no loop) | 0.525 | 0.525 |

- Early-decode answer NLL by loop depth: `k=0: 9.575 -> k=2: 0.192 -> k=4: 0.091 -> k=6: 0.077 -> k=8: 0.075 -> k=10: 0.077` (used progressively).
- Critical fix: **unfreeze the looped block (layers 8-15)**. Frozen loop (v5a) gave `full == direct == 0.525` (inert).
- Negative diagnostic: linear per-step node probe stays near chance (~0.017, chance 0.01), node CE 4.17 -> 4.09 (chance ln(100)=4.605). This is a causal/behavioral gain, **not** evidence of linearly readable per-step node representations.

## What's in this repo

- `paper/` — publication-style PDF + HTML source (`lfm2_looped_latent_hard10_v5b2.*`)
- `v5b2_results/` — raw JSON outputs (n100/n500 summaries + per-mode + node-acc sweep + early-decode)
- `lfm2_research_by_me/` — packaged share folder (success / in-progress note / archive)
- `kaggle_v5b2_gate.ipynb` — n100 gate notebook (repro)
- `kaggle_v5b2_n500_gate.ipynb` — n500 confirm notebook
- `HANDOFF_*.md`, `RENCANA_*.md` — experiment handoffs/plan

## Reproduce (Kaggle, T4)

1. Open `kaggle_v5b2_gate.ipynb` on Kaggle (GPU T4, Internet ON).
2. Run All. The notebook downloads the hard 10-hop data and warm-start checkpoint (gdown) and writes JSON outputs.
3. n500 confirm uses `kaggle_v5b2_n500_gate.ipynb` with the n100 kernel as a kernel source.

## Honest limitations

- 1 task (hard 10-hop ProsQA synthetic), 1 model (LFM2-350M), 1 setup/seed.
- No GSM8K / general reasoning benchmark, no multi-seed variance.
- No ablation isolating the auxiliary node-readout CE contribution.
- Node probe is linear at one readout position (negative result).
- No latency/cost benchmark.

## Citation (draft)

```text
Ramadhan, I. (2026). Inner-Block Latent Recurrence on a Small Hybrid LLM:
A Causal Mechanistic Case Study on Hard 10-Hop ProsQA (LFM2-350M).
Technical report.
```
