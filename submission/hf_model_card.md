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

# Inner-Block Latent Recurrence — LFM2-350M (v5b2, ready to use & test)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IkramRamadhan08/-inner-block-latent-recurrence-lfm2/blob/main/notebooks/quickstart_colab.ipynb)
[![Open In Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/kernels/scriptcontent/ikramramadhan13/v5b2-latent-lfm2-quickstart)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25822306.svg)](https://doi.org/10.5281/zenodo.25822306)

**Technical report / behavioral proof-of-concept (not peer-reviewed).** A **frozen, ready-to-run checkpoint** plus standalone inference/eval code and interactive Colab + Kaggle notebooks: no extra training, no Google Drive downloads needed to test.

> **What this is:** `LiquidAI/LFM2-350M` with middle layers **8-15** iterated `K=10` times in hidden-state space (`full`), without chain-of-thought tokens or token re-embedding. The looped block was unfrozen and trained on hard 10-hop ProsQA (`train_4k`). This checkpoint is seed123, selection-fix step 200 — the canonical n500 reference checkpoint.

## Quickstart (3 commands, GPU or CPU)

```bash
pip install -r code/requirements.txt
python code/cli.py --prompt "Maya is a blorpus. Every yumpus is a rorppus. ... Is Maya a zumpus or a grompus?"
python code/cli.py --data data/valid.json --n 20 --compare --sweep
```

Or from Python (any Colab / Kaggle / local GPU):

```python
from huggingface_hub import hf_hub_download
import sys, json
sys.path.insert(0, "/content")  # or /kaggle/working
hf_hub_download("eightttttt/inner-block-latent-recurrence-lfm2", "code/engine.py",
                local_dir="/content")
import engine
eng, tok = engine.load_engine()          # downloads the frozen checkpoint automatically
examples = json.load(open("/content/data/valid.json", encoding="utf-8"))
print(engine.generate(eng, tok, examples[0]["question"], k=10, ablate="full"))
for mode in ("full", "noloop", "zero"):
    r = engine.evaluate(eng, tok, examples, n=20, k=10, ablate=mode)
    print(mode, r["acc"], r["acc_orig"], r["acc_swap"])
```

**Interactive testing:** use `python code/cli.py --interactive` (type any ProsQA question, switch `k=2` / `k=6` / `k=10`), or run the one-click notebooks:

| Platform | Notebook | What it does |
|---|---|---|
| **Google Colab** | [`notebooks/quickstart_colab.ipynb`](notebooks/quickstart_colab.ipynb) ([Open in Colab](https://colab.research.google.com/github/IkramRamadhan08/-inner-block-latent-recurrence-lfm2/blob/main/notebooks/quickstart_colab.ipynb)) | T4 GPU, load frozen checkpoint, compare `full/noloop/zero`, k-depth NLL sweep, edit-your-own question |
| **Kaggle** | [`notebooks/quickstart_kaggle.ipynb`](notebooks/quickstart_kaggle.ipynb) / [Kaggle kernel](https://www.kaggle.com/kernels/scriptcontent/ikramramadhan13/v5b2-latent-lfm2-quickstart) | Same on Kaggle T4 (enable GPU + Internet in kernel settings); full canonical gate notebooks also linked below |
| **Local / CLI** | [`code/cli.py`](code/cli.py) | `--prompt`, `--compare`, `--sweep`, `--interactive`, `--json-out` |

`data/valid.json` is the **HARD_VALID** demo split (300 hard 10-hop examples) bundled so the quickstart works offline from Drive; it is not used to claim test numbers.

## Canonical Results (v5b2, selection-fix)

Balanced original + swapped answer order, greedy decode `max_new=32`, layers 8-15, `k=10`.

| Condition | n100 (3-seed, 200 rows/seed) | n500 (3-seed, 1000 rows/seed) |
|---|---:|---:|
| `full` (loop k=10) | **0.643 ± 0.030** | **0.581 ± 0.015** |
| `noloop` (same ckpt, single pass) | 0.487 ± 0.063 | 0.474 ± 0.066 |
| `zero` (loop state zeroed) | 0.000 ± 0.000 | 0.000 (confirmed) |

- **Mean gap (full − noloop):** n100 `+0.157 ± 0.038`; n500 `+0.107 ± 0.081` (direction consistent **3/3** seeds; seed456 `+0.045`).
- **Apple-to-apple n500 controls:** `mean_ablation = 0.000`; clean same-protocol `direct_finetuned = 0.448` (last-match) / `0.548` (first-match). *A prior `0.266` direct figure was an invalid wrong-CoT-checkpoint artifact and is only mentioned as such, never used as a result.*
- **Depth/latency diagnostics:** answer NLL `9.575 → 0.192 → 0.091 → 0.077` at `k=0,2,4,6`; accuracy saturates near `k=4-6`; fixed `k=10` costs `15656 ms/sample` vs `936 ms/sample` for `noloop` (~16.7×, T4, batch=1).
- **Confound closure:** removing the auxiliary node-readout loss still gives `full 0.630 / noloop 0.495 / zero 0.000` (+0.135 at n100); linear node probe remains near chance.

![Visual abstract](paper/figures/visual_abstract.png)
![Loop architecture](paper/figures/fig6_architecture.png)
![Canonical 3-seed n500](paper/figures/fig3_multiseed_n500.png)
![Controls (corrected) and latency](paper/figures/fig5_controls_n500_corrected.png)
![Answer NLL vs depth](paper/figures/fig1_nll_vs_k.png)
![Accuracy vs depth](paper/figures/fig2_acc_vs_k.png)

## Repository Contents (frozen release)

```text
checkpoints/seed123_selfix_k10_step0200.pt   # frozen canonical checkpoint (sha256 09461317...)
mechanism_config.json                        # loop config, checkpoint hash, canonical metrics
code/engine.py                               # self-contained inference + eval engine
code/cli.py                                  # interactive / batch CLI
code/v5b2_lib.py, prosqa_proto.py, reproduce_n100_gate.py  # full canonical reproduction source
code/requirements.txt
data/valid.json                              # HARD_VALID demo split (interactive testing)
notebooks/quickstart_colab.ipynb             # one-click Colab
notebooks/quickstart_kaggle.ipynb            # Kaggle T4
paper/lfm2_looped_latent_hard10_v5b2.pdf|.tex|.html
paper/figures/*.png                          # canonical figures (incl. fig5_controls_n500_corrected.png)
LICENSE (Apache-2.0 code), NOTICE (CC BY 4.0 report)
```

Checkpoint integrity: `seed123_selfix_k10_step0200.pt`, 1,413,623,023 bytes, SHA-256 `09461317c5759836c400d69eb65811dc62ccdc5c56ee700d6f11ab3529ee9404` (LFS frozen; identical to the file used for the canonical results).

## Full reproduction / paper

- **Full report:** [`paper/lfm2_looped_latent_hard10_v5b2.pdf`](paper/lfm2_looped_latent_hard10_v5b2.pdf)
- **GitHub (scripts, raw frozen JSON results, gate notebooks):** https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2
- **Kaggle canonical gate notebooks:** `ikramramadhan13/v5b2-latent-lfm2`, `v5b2-latent-lfm2-n500`, `v5b2-latent-lfm2-t2t3`, `v5b2-latent-lfm2-t1-noaux`
- **Zenodo (canonical results):** https://doi.org/10.5281/zenodo.25822306 (version DOI; concept DOI `10.5281/zenodo.25704641`)

## Scope and Limitations

- **Narrow evidence:** 1 model (LFM2-350M), 1 task family (hard 10-hop ProsQA), 3 seeds. Not a general reasoning claim and not peer-reviewed.
- The n500 margin is modest and high-variance (across-seed 95% *t*-interval for the mean gap ≈ `[-0.09, +0.31]`); the direction is consistent but magnitude is not statistically decisive.
- Per-step node readability is unresolved (linear node probe near chance at the measured position).
- Adaptive halting and gated residual state are **planned follow-up work**, not features of this checkpoint.

## Citation

```bibtex
@misc{ramadhan2026innerblock,
  author = {Ramadhan, Ikram},
  title  = {Causal Behavioral Evidence for Inner-Block Latent Recurrence in LFM2-350M on Hard 10-Hop ProsQA},
  year   = {2026},
  doi    = {10.5281/zenodo.25822306},
  url    = {https://doi.org/10.5281/zenodo.25822306},
  note   = {Technical report / proof-of-concept, not peer-reviewed}
}
```

## License / Third-Party Assets

- **Code / reproduction kit:** Apache-2.0.
- **Paper / report text and figures:** CC BY 4.0.
- **Third-party assets:** `LiquidAI/LFM2-350M` base weights are not redistributed here and remain subject to the upstream license; bundled `data/valid.json` is a derived ProsQA evaluation split (Coconut / ProsQA upstream license applies).
