---
language:
- en
license: apache-2.0
base_model: LiquidAI/LFM2-350M
tags:
- latent-reasoning
- looped-transformer
- recurrent-depth
- test-time-compute
- lfm2
- prosqa
- multi-hop-reasoning
- causal-ablation
- proof-of-concept
library_name: transformers
pipeline_tag: text-generation
---

# Causal Behavioral Evidence for Inner-Block Latent Recurrence in LFM2-350M on Hard 10-Hop ProsQA

**Technical report / behavioral proof-of-concept (not peer-reviewed)**

> **Status:** Independent technical report / proof-of-concept (**not peer-reviewed**). This repository documents an experiment and reproduction artifact, not a production model release.

![Visual abstract](paper/figures/visual_abstract.png)

## Abstract

Explicit chain-of-thought (CoT) improves multi-hop reasoning but externalizes intermediate computation as tokens. We ask whether a compact hybrid language model can obtain extra computation *inside* its hidden states without emitting CoT tokens. We introduce **inner-block latent recurrence** on **LiquidAI LFM2-350M** (a 350M-parameter hybrid conv-attention model): after a standard prompt pass, the hidden-state sequence is iterated `K=10` times through middle layers **8-15**, with no token re-embedding or appended latent tokens; only the looped block is unfrozen during training.

On **hard 10-hop ProsQA** (depth 10, distractor 6; balanced original/swapped answer order), a three-seed selection-fix evaluation gives `full 0.581 ± 0.015` vs. same-checkpoint single-pass `noloop 0.474 ± 0.066` at n500 (1000 rows/seed; mean gap `+0.107 ± 0.081`, direction 3/3) and `0.643 ± 0.030` vs. `0.487 ± 0.063` at n100 (`+0.157 ± 0.038`). Zeroing the loop state and replacing it with its global mean both collapse accuracy to `0.000`; a clean same-protocol separately finetuned no-loop model reaches `0.448` (last-match; `0.548` first-match) at n500 (prior `0.266` was a wrong CoT checkpoint artifact), and removing the auxiliary node-readout loss preserves the gain (`+0.135` at n100). Answer NLL drops sharply by `k=2`, accuracy saturates near `k=4-6`, and fixed `k=10` costs ~16.7x single-pass latency.

The n500 margin is modest and high-variance (one seed yields `+0.045`; with three seeds the across-seed 95% *t*-interval for the mean gap is approximately `[-0.09, +0.31]`), a linear node probe remains near chance, and evidence covers one model, one task family, and three seeds. We therefore present a **behavioral proof-of-concept rather than a general reasoning claim**, and release code, frozen results, figures, and a reference checkpoint for replication.

## Method (at a glance)

- **Base model:** `LiquidAI/LFM2-350M`
- **Looped block:** layers 8-15, `k=10` inner iterations, latent-state refinement (no CoT tokens)
- **Training condition:** looped block unfrozen/trained; all comparisons use same-checkpoint ablations and a separately trained no-loop model
- **Task:** hard 10-hop ProsQA (`depth=10`, `distractor=6`)
- **Evaluation:** balanced original+swapped answer order, greedy decode (`max_new=32`), n100 gate + n500 3-seed confirmation
- **Controls/ablations:** `noloop` (same checkpoint, single pass), `zero`, `mean_ablation`, `direct_finetuned`

## Main Results (canonical, selection-fix)

| Condition | n100 (3-seed, 200 rows/seed) | n500 (3-seed, 1000 rows/seed) |
|---|---:|---:|
| `full` (loop k=10, layers 8-15) | **0.643 +/- 0.030** | **0.581 +/- 0.015** |
| `noloop` (same ckpt, single pass) | 0.487 +/- 0.063 | 0.474 +/- 0.066 |
| `zero` (loop state zeroed) | 0.000 +/- 0.000 | 0.000 (confirmed) |

- **Mean gap (full - noloop):** n100 `+0.157 +/- 0.038`; n500 `+0.107 +/- 0.081` (direction consistent 3/3 seeds).
- **Causal/compute controls (n500):** `mean_ablation = 0.000`, clean `direct_finetuned = 0.448` (last-match; `0.548` first-match; prior `0.266` was a wrong CoT checkpoint artifact).
- **Note:** n500 gap is modest and high-variance (seed456 `+0.045`; across-seed 95% *t*-interval for the mean gap ≈ `[-0.09, +0.31]`), so the effect direction is consistent across all 3 seeds but the magnitude is not statistically decisive.

## Available Checkpoint (Hugging Face)

This repository includes a canonical trained checkpoint (PyTorch):

- `checkpoints/seed123_selfix_k10_step0200.pt` — seed123, selection-fix, step 200, k=10 (canonical n500 reference checkpoint)

> The checkpoint is a research/reproduction artifact. Loading requires the code from the GitHub repository and the base model `LiquidAI/LFM2-350M` (subject to upstream license).

## Visualizations (canonical results)

![Loop architecture](paper/figures/fig6_architecture.png)
![3-seed n500](paper/figures/fig3_multiseed_n500.png)
![Paired gap and 95% t-interval](paper/figures/fig4_gap_summary.png)
![Controls and latency](paper/figures/fig5_controls_latency.png)
![Early-decode NLL](paper/figures/fig1_nll_vs_k.png)
![Accuracy vs depth](paper/figures/fig2_acc_vs_k.png)

## Paper and Reproduce

- **Full report (PDF):** [`paper/lfm2_looped_latent_hard10_v5b2.pdf`](paper/lfm2_looped_latent_hard10_v5b2.pdf) (LaTeX source and figures also included in this repository)
- **Code / paper / frozen results:** https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2
- **Quick gate:** `python repro/reproduce_n100_gate.py --out_dir ./artifacts --n 100` (see `REPRODUCE.md`)
- **Release/tag:** `v0.1-poc`

## Scope and Limitations

- Evidence is narrow: **1 task** (hard 10-hop ProsQA), **1 model** (LFM2-350M), n100 + n500 confirmation.
- This is **not** a general reasoning claim and **not** a peer-reviewed result.
- Per-step node readability remains an open question (linear node probe near chance at the measured position).
- No legacy baseline is used; all comparisons are against `noloop`, `zero`, `mean_ablation`, and clean `direct_finetuned` (corrected; see `v5b2_results/direct_4k_clean/`).

## Citation

- **DOI (Zenodo, latest version):** https://doi.org/10.5281/zenodo.25704641
- **Code / paper / frozen results:** https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2

```bibtex
@misc{ramadhan2026innerblock,
  author = {Ramadhan, Ikram},
  title  = {Causal Behavioral Evidence for Inner-Block Latent Recurrence in LFM2-350M on Hard 10-Hop ProsQA},
  year   = {2026},
  doi    = {10.5281/zenodo.25704641},
  url    = {https://doi.org/10.5281/zenodo.25704641},
  note   = {Technical report / proof-of-concept, not peer-reviewed}
}
```

## License / Third-Party Assets

- **Code / reproduction kit:** Apache-2.0.
- **Paper / report text and figures:** CC BY 4.0.
- **Third-party assets:** no `LiquidAI/LFM2-350M` base weights and no ProsQA dataset files are redistributed here. Base model and dataset remain subject to their upstream licenses.
