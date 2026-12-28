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

# Inner-Block Latent Recurrence on a Small Hybrid LLM

**A behavioral proof-of-concept on hard 10-hop ProsQA (LFM2-350M)**

> **Status:** Independent technical report / proof-of-concept (**not peer-reviewed**). This repository documents an experiment and reproduction artifact, not a production model release.

## Abstract

We study whether a small hybrid language model can gain multi-hop reasoning capacity by *recurrently refining hidden states inside the model*, rather than emitting explicit chain-of-thought tokens. Concretely, we apply **inner-block latent recurrence** to **LiquidAI LFM2-350M** (a 350M-parameter hybrid conv-attention model), looping middle layers **8-15** for `K=10` inner iterations in hidden-state space (no token re-embedding, no generated CoT).

On **hard 10-hop ProsQA** (depth 10, distractor 6), the trained looped model substantially outperforms its own single-pass (`noloop`) control under an apple-to-apple evaluation protocol. Causal ablations (`zero` / `mean_ablation`) collapse performance, and a matched-compute control (`direct_finetuned`) remains far below the looped model, indicating that the gain comes from latent recurrence rather than extra compute or prompt/selection artifacts.

## Method (at a glance)

- **Base model:** `LiquidAI/LFM2-350M`
- **Looped block:** layers 8-15, `k=10` inner iterations, latent-state refinement (no CoT tokens)
- **Training condition:** looped block unfrozen/trained (a frozen loop was inert: `full == direct == 0.525`, used only as warm-start, not a fair baseline)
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
- **Causal/compute controls (n500):** `mean_ablation = 0.000`, `direct_finetuned = 0.266`.
- **Note:** n500 gap is modest/high-variance (seed456 gap +0.045 misses 0.05 by a small margin); effect direction is consistent across all 3 seeds.

## Available Checkpoint (Hugging Face)

This repository includes a canonical trained checkpoint (PyTorch):

- `checkpoints/seed123_selfix_k10_step0200.pt` — seed123, selection-fix, step 200, k=10 (canonical n500 reference checkpoint)

> The checkpoint is a research/reproduction artifact. Loading requires the code from the GitHub repository and the base model `LiquidAI/LFM2-350M` (subject to upstream license).

## Reproduce

- **Code / paper / frozen results:** https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2
- **Quick gate:** `python repro/reproduce_n100_gate.py --out_dir ./artifacts --n 100` (see `REPRODUCE.md`)
- **Release/tag:** `v0.1-poc`

## Scope and Limitations

- Evidence is narrow: **1 task** (hard 10-hop ProsQA), **1 model** (LFM2-350M), n100 + n500 confirmation.
- This is **not** a general reasoning claim and **not** a peer-reviewed result.
- Per-step node readability remains an open question (linear node probe near chance at the measured position).
- The historical `direct 0.525` (frozen-loop v5a) is not an apple-to-apple baseline for v5b2.

## Citation

```bibtex
@misc{ramadhan2026latentloop,
  author = {Ramadhan, Ikram},
  title  = {Inner-Block Latent Recurrence on a Small Hybrid LLM: A Behavioral Proof-of-Concept on Hard 10-Hop ProsQA (LFM2-350M)},
  year   = {2026},
  note   = {Technical report / proof-of-concept, not peer-reviewed. Zenodo DOI pending.},
  url    = {https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2}
}
```

## License / Third-Party Assets

- **Code / reproduction kit:** Apache-2.0.
- **Paper / report text and figures:** CC BY 4.0.
- **Third-party assets:** no `LiquidAI/LFM2-350M` base weights and no ProsQA dataset files are redistributed here. Base model and dataset remain subject to their upstream licenses.
