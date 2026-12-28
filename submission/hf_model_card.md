---
language:
- en
license: apache-2.0
base_model: LiquidAI/LFM2-350M
tags:
- latent-reasoning
- looped-transformer
- recurrent-depth
- lfm2
- prosqa
- multi-hop-reasoning
- proof-of-concept
library_name: transformers
pipeline_tag: text-generation
---

# Inner-Block Latent Recurrence on LFM2-350M (Hard 10-Hop ProsQA)

> **Status: technical report / proof-of-concept (not peer-reviewed).** This card documents an experiment/reproduction artifact, not a production model release.

## Summary

This work tests **inner-block latent recurrence** on `LiquidAI/LFM2-350M` (hybrid conv-attention, 350M): looping middle layers **8-15** (`k=10`) in hidden-state space (no CoT tokens, no token re-embedding) to improve hard 10-hop ProsQA.

Key condition: the looped block must be **unfrozen/trained**. A frozen loop was inert (`full == direct == 0.525`) and is used only as initial weights, not as a fair baseline.

## Canonical results (fair, apple-to-apple)

Balanced eval: each example scored in original + swapped answer order, greedy decode (`max_new=32`).

| Condition | n100 (200 rows) | n500 3-seed selection-fix (mean±std, 1000 rows/seed) |
|---|---:|---:|
| `full` (loop k=10, layers 8-15) | **0.615** | **0.581 ± 0.015** |
| `noloop` (same ckpt, single pass) | 0.415 | 0.474 ± 0.066 |
| `zero` (loop state zeroed) | 0.000 | 0.000 (prior confirm) |

- Mean gap (full-noloop, n500 3-seed): **+0.107 ± 0.081** (direction 3/3; seed456 gap-miss +0.045).
- `mean_ablation`: 0.000. `direct_finetuned`: 0.266.
- The historical `direct 0.525` (frozen-loop v5a) is **not** an apple-to-apple baseline for v5b2.

## Scope / limitations

- Evidence is narrow: **1 task** (hard 10-hop ProsQA), **1 model** (LFM2-350M), n100 + n500 confirm.
- Not a general reasoning claim; not peer-reviewed.
- Per-step node readability is still an open question (linear node probe near chance at measured position).

## Reproduce

- Code / paper / frozen results: https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2
- Quick reproduce: `python repro/reproduce_n100_gate.py --out_dir ./artifacts --n 100` (see `REPRODUCE.md`)
- Release/tag: `v0.1-poc`

## Citation

```bibtex
@misc{ramadhan2026latentloop,
  author = {Ramadhan, Ikram},
  title = {Inner-Block Latent Recurrence on a Small Hybrid LLM: A Behavioral Proof-of-Concept on Hard 10-Hop ProsQA (LFM2-350M)},
  year = {2026},
  howpublished = {GitHub repository / technical report (not peer-reviewed; Zenodo DOI pending)},
  url = {https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2}
}
```

## License and third-party assets

- **Code/reproduction kit:** Apache-2.0.
- **Paper/report text and figures:** CC BY 4.0.
- **Third-party assets:** no `LiquidAI/LFM2-350M` weights and no ProsQA dataset files are bundled here. Base model and ProsQA data remain governed by their upstream licenses; check those licenses before redistributing derived weights or packaged builds.
