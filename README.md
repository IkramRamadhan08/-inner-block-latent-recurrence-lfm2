# Causal Behavioral Evidence for Inner-Block Latent Recurrence in LFM2-350M on Hard 10-Hop ProsQA

> **Headline (fair, apple-to-apple):** loop layers 8-15 (`k=10`, no CoT tokens) -> n100 `full 0.615 / noloop 0.415 / zero 0.000`; n500 3-seed selection-fix (canonical) `full 0.581±0.015 / noloop 0.474±0.066 / zero 0.000` (gap `+0.107±0.081`, direction 3/3; seed456 `+0.045`), `mean_ablation 0.000`, `direct_finetuned 0.266`. **Proof-of-concept, 1 task, 1 model, not peer-reviewed.**

Proof-of-concept study of **inner-block latent recurrence** on `LiquidAI/LFM2-350M` (hybrid conv-attention, 350M).  
We test whether looping middle layers in hidden-state space (no CoT tokens, no token re-embedding) causally improves hard 10-hop ProsQA.

- **Paper (PDF):** [`paper/lfm2_looped_latent_hard10_v5b2.pdf`](paper/lfm2_looped_latent_hard10_v5b2.pdf) · **source:** [`paper/*.tex`](paper/lfm2_looped_latent_hard10_v5b2.tex) / [`*.html`](paper/lfm2_looped_latent_hard10_v5b2.html)
- **Reproduce:** `python repro/reproduce_n100_gate.py` (selection-fix) · **clean sequential lab:** `../latent_loop_lab/` (sibling folder: `01–03` recipe + `04_halting.py` + residual/Titans templates; to be published as companion repo before release)

<details>
<summary>Kaggle run links (7 notebooks + confirmations)</summary>

- **Kaggle n100 gate notebook:** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2
- **Kaggle n500 confirm notebook:** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-n500
- **T2+T3 (acc-by-k + latency):** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t2t3
- **T1 no-aux ablation:** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t1-noaux
- **T4 seeds (robustness):** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t4-seed123 , https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t4-seed456
- **T4b selection-fix:** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t4b-seed123 , https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t4b-seed456 , https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-t4b-seed42
- **n500 selection-fix confirm:** https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-n500-selfix-confirm
- **n500 apple-to-apple controls (GPU eval-only):** https://www.kaggle.com/code/ikramramadhan13/v5b2-apple2apple-n500-gpu
- **n500 multiseed GPU (selection-fix, COMPLETE):** https://www.kaggle.com/code/ikramramadhan13/v5b2-multiseed-n500-seed42-gpu , https://www.kaggle.com/code/ikramramadhan13/v5b2-multiseed-n500-seed123-gpu , https://www.kaggle.com/code/ikramramadhan13/v5b2-multiseed-n500-seed456-gpu

</details>

> **Status:** technical report / proof-of-concept (**not peer-reviewed**).  
> Evidence is narrow: 1 task (hard 10-hop ProsQA), 1 model, n100 + n500 confirm. n500 apple-to-apple controls and **n500 multiseed (3-seed, selection-fix, per-seed checkpoints)** are in. See the 3-seed table below (direction consistent; gap modest/high-variance at n500).

## Quick reproduce

### Option A — Python script (no Kaggle, recommended)
```bash
pip install -r requirements.txt
python repro/reproduce_n100_gate.py --out_dir ./artifacts --n 100
```
Auto-downloads the public hard-10-hop data + v5a warm-start checkpoint (gdown) and writes gate JSONs under `./artifacts/v5b2/results/...`. Full steps & eval-only mode: **[REPRODUCE.md](REPRODUCE.md)**.

> **Why v5a if it was inert?** v5a is the *frozen-loop negative control* (`full = direct = 0.525`, `noloop = 0.500`); it is used **only as initial weights**, not as the reported result. The v5b2 gain comes from the single fix `unfreeze_loop()` (layers 8–15 trainable) plus hard-10-hop training. The causal gate compares `full / noloop / zero` **on the trained v5b2 checkpoint**, not v5a vs v5b2. Base-init vs warm-start is a separate planned ablation.

### Option B — Kaggle notebook
1. Open **`kaggle_v5b2_gate.ipynb`** in Kaggle (or the link above).
2. Settings: **GPU T4** + **Internet ON** → **Run All**.
3. The notebook auto-downloads the hard 10-hop ProsQA data and warm-start checkpoint (gdown) and produces the n100 causal gate (`full / noloop / zero`).
4. For the n500 confirm (selection-fix, canonical): run **`kaggle_v5b2_n500_selfix_confirm.ipynb`** with the matching kernel output attached as data source.

Expected signal (n100): `full > noloop` by a clear margin and `zero` collapses to ~0. See `v5b2_results/` for reference JSONs.

## TL;DR (what this shows)

- A loop over layers **8-15** (`k=10`) in hidden-state space gives a **causal/behavioral gain** on hard 10-hop ProsQA.
- The critical condition: the looped block must be **unfrozen/trained**. A frozen loop (v5a) was inert (`full == direct == 0.525`) and is used **only as initial weights**, never as a fair baseline comparison.
- Per-step node readability is still an open question (linear node probe is near chance at the measured position) — motivates explicit cross-iteration state in future work.

## Main Results (causal ablation)

Balanced evaluation: each example scored in original + swapped answer order (`n` examples = `2n` rows), greedy decode (`max_new=32`).

| Condition | n100 acc (200 rows) | n100 orig/swap | n500 acc (1000 rows, 3-seed selection-fix, mean±std) |
|---|---:|---:|---:|
| `full` (loop k=10, layers 8-15) | **0.615** | 0.63 / 0.60 | **0.581 ± 0.015** |
| `noloop` (same ckpt, single pass) | 0.415 | 0.44 / 0.39 | 0.474 ± 0.066 |
| `zero` (loop state zeroed) | 0.000 | 0.00 / 0.00 | 0.000 (prior confirm) |

> **Fairness rule (important):** the historical `direct 0.525` from the old frozen-loop v5a run is **NOT** an apple-to-apple baseline for v5b2 (different run, frozen loop) and must **not** be used in gain claims. The only fair no-loop comparisons are **`noloop`** (same v5b2 checkpoint, single pass) and **`direct_finetuned`** below (separate no-loop checkpoint, same data recipe/split family). The fixed pre-registered gate threshold `full > 0.555` originates from that old reference but remains unchanged as a threshold only.

**n500 multiseed per-seed (selection-fix, the canonical n500):**

| Seed (best step) | full | noloop | gap | Direction |
|---|---:|---:|---:|:---:|
| 123 (`step0200`) | 0.578 | 0.522 | +0.056 | full > noloop |
| 456 (`step0300`) | 0.565 | 0.520 | +0.045 | full > noloop |
| 42 (`step0400`) | 0.601 | 0.380 | +0.221 | full > noloop |
| **Mean ± std** | **0.581 ± 0.015** | **0.474 ± 0.066** | **+0.107 ± 0.081** | 3/3 positive |

**Fair deltas (n500, 3-seed mean):** `full - noloop = +0.107` (same-checkpoint ablation, mean). `full - direct_finetuned = +0.315` vs `direct_finetuned 0.266` (separate no-loop ckpt, same data recipe/split family).  
**Gate (n500, 3-seed):** `full > 0.555` PASS (3/3), `mean gap >= 0.05` PASS, but **per-seed gap not uniform** (seed456 +0.045). `zero` collapse PASS (prior confirm). => **Direction GREEN; margin modest/high-variance.**

> **Reconciliation (two earlier n500 numbers):** `0.601/0.380` was seed42 (step400); `0.578/0.522` was seed123 (step200). Both are real selection-fix runs — different seeds, not a contradiction. The 3-seed table above is the canonical final n500.

### Apple-to-apple controls (n100 CPU + n500 GPU, eval-only, same checkpoint/protocol)

Eval-only (no retrain), same HARD 10-hop splits/checkpoint family (`t4b seed123 selfix step0200`; mean computed from `HARD_VALID` n=100, no test leakage). This separates *same-checkpoint ablations* from a *separately finetuned direct baseline*.

| Condition | n100 acc (200 rows) | n100 orig/swap | n500 acc (1000 rows) | n500 orig/swap | n500 avg tok / trunc |
|---|---:|---:|---:|---:|---|
| `mean_ablation` (same v5b2 ckpt; loop states replaced by global mean, layers 8-15) | **0.000** | 0.00 / 0.00 | **0.000** | 0.000 / 0.000 | 32.0 / 1000 |
| `direct_finetuned` (separate no-loop checkpoint, same data recipe/split family) | **0.285** | 0.26 / 0.31 | **0.266** | 0.266 / 0.266 | 25.15 / 543 |

Both controls collapse or stay far below `full` at n500 (`full` 3-seed mean `0.581±0.015`, `direct_finetuned 0.266`), confirming the gain depends on the *content of the recurrent hidden state*, not a static mean shortcut or extra depth alone.

> Note: `noloop` in the main table is the **same v5b2 checkpoint** run with a single pass (no repeated loop). `direct_finetuned` above is a **different checkpoint** (direct model finetuned separately on the same data recipe/split family) — this is the fair no-loop comparator. Old `direct 0.525` (v5a) is historical only, never mixed into the fair tables. n100 controls ran on Kaggle CPU; n500 controls are the GPU eval-only resplit (`v5b2-apple2apple-n500-gpu`, same checkpoints/splits, no retrain).

### Mechanistic diagnostics

- **Early-decode answer NLL by loop depth** (n100): `k=0: 9.575 -> k=2: 0.192 -> k=4: 0.091 -> k=6: 0.077 -> k=8: 0.075 -> k=10: 0.077` (sharp drop, then plateau).
- **Accuracy by loop depth k** (n100, T2): `k=0: 0.000, k=2: 0.500, k=4: 0.585, k=6: 0.650, k=8: 0.610, k=10: 0.615` (saturates around k=4–6).
- **Node linear probe (negative):** ~`0.013 / 0.016 / 0.016 / 0.017` at steps 100/200/300/400 (chance ~0.01). Node CE `4.17 -> 4.09` (chance `ln(100)=4.605`).
- **T1 confound ablation (no node_readout_CE, answer CE only, same config):** `full 0.630 / noloop 0.495 / zero 0.000` (gap +0.135, gate GREEN) — gain is **not** caused by aux loss. (But gap smaller than v5b2 +aux: +0.135 vs +0.200; noloop higher 0.495 vs 0.415.)
- **Latency (T4, T3, fixed k=10):** `noloop 936 ms/sample`, `full k=10 15656 ms/sample`, `zero 1814 ms/sample` (batch=1, max_new=32). Since accuracy saturates around k=4–6, adaptive halting is the planned follow-up to allocate depth on demand.
- **Multi-seed robustness (T4, n100, 3 seeds incl. original):** seed42 `full 0.615 / noloop 0.415 / zero 0.0` (gap +0.200), seed123 `0.59 / 0.485 / 0.0` (+0.105), seed456 `0.54 / 0.48 / 0.0` (+0.060). Mean±std: `full 0.582±0.038`, `noloop 0.460±0.039`, `zero 0.000±0.000`, `gap +0.122±0.072`. Direction consistent; magnitude variable (seed456 smallest gap +0.060 under noisy node-probe selector) => **partial robustness**.
- **Selection-fix follow-up (T4b, 3 seeds, n100):** diagnosis = original gate picked ckpt by `node_acc` noise. Fix (recipe only): select by full-probe answer acc. seed42 selfix `full 0.615 / noloop 0.415 / zero 0.0` (gap +0.200, step400), seed123 selfix `0.675 / 0.535 / 0.0` (gap +0.140, step200), seed456 selfix `0.640 / 0.510 / 0.0` (gap +0.130, step300). Mean±std: `full 0.643±0.030`, `noloop 0.487±0.063`, `zero 0.000±0.000`, `gap +0.157±0.038`. All behavioral/causal checks pass.
- **n500 multiseed GPU (COMPLETE, canonical):** per-seed selection-fix checkpoints `seed42 -> step0400`, `seed123 -> step0200`, `seed456 -> step0300`. Results: `123: 0.578/0.522 (+0.056)`, `456: 0.565/0.520 (+0.045)`, `42: 0.601/0.380 (+0.221)`; mean `full 0.581±0.015`, `noloop 0.474±0.066`, `gap +0.107±0.081`. Direction consistent; seed456 gap misses 0.05 by 0.005 (high variance, noloop seed42 outlier-low). An earlier `seed42` run wrongly used `step0200` (degenerate `noloop 0.018`, 971/1000 empty) is quarantined under `v5b2_results/audit/` and **excluded**.

## What is / is not claimed

**Claimed (proof of concept):** inner-block latent recurrence can causally improve hard 10-hop ProsQA accuracy in this setting when the looped block is trained/unfrozen; the gain survives a no-aux confound ablation (T1); the causal direction (full>noloop, zero collapse) replicates across 3 seeds (n100) and confirms at n500.

**Scope / next (v6):** validation currently centers on one task and model. Apple-to-apple controls (`mean_ablation` + `direct_finetuned`) and 3-seed n500 multiseed (selection-fix) are complete; causal direction is consistent 3/3 but n500 gap is modest/high-variance (seed456 +0.045 misses 0.05). Next: adaptive halting, gated residual, broader task generalization (v6) — planned, not claimed.

## Repository Structure

```text
.
├── README.md
├── REPRODUCE.md                          # step-by-step reproduction (no Kaggle)
├── LICENSE                               # Apache-2.0 (code)
├── NOTICE                                # copyright + CC BY 4.0 report notice
├── requirements.txt
├── repro/                                # plain Python reproduction scripts (no Kaggle)
│   ├── reproduce_n100_gate.py            # main: train+eval n100 causal gate
│   ├── prosqa_proto.py                   # ProsQA prompt/helpers (extracted)
│   ├── v5b2_lib.py                       # v5b2 engine/train/eval (extracted)
│   └── requirements.txt
├── paper/
│   ├── lfm2_looped_latent_hard10_v5b2.pdf   # paper (read this first)
│   ├── lfm2_looped_latent_hard10_v5b2.html  # editable HTML source
│   ├── lfm2_looped_latent_hard10_v5b2.tex   # arXiv-ready LaTeX source
│   └── figures/                          # fig1_nll_vs_k.png, fig2_acc_vs_k.png
├── submission/                           # env-driven Zenodo/arXiv submission kit
│   ├── .env.example                      # copy to .env (gitignored) and fill in
│   ├── README.md
│   ├── prepare_submission.py             # generate metadata drafts + arxiv_main.tex
│   └── zenodo_deposit.py                 # create Zenodo *draft* (never auto-publishes)
├── v5b2_results/                         # frozen JSON outputs (source of truth)
│   ├── hard10_loop_v5b2_4k_n100_{full,noloop,zero,summary}.json
│   ├── hard10_loop_v5b2_4k_n500_{full,noloop,zero,summary}.json
│   ├── hard10_loop_v5b2_4k_n500_selfix_{full,noloop,zero,summary}.json
│   ├── hard10_loop_v5b2_4k_seed{42,123,456}_selfix_n100_summary.json
│   ├── hard10_loop_v5b2_4k_t4_{seed123,seed456}_n100_summary.json
│   ├── hard10_loop_v5b2_4k_t2t3_acc_latency_n100.json
│   ├── hard10_loop_v5b2_4k_n500_apple2apple_{mean,direct_finetuned,fast_summary}.json
│   ├── audit/                                # quarantined invalid-checkpoint run (do NOT cite)
│   └── ... (24 JSON files in root + 3 quarantined in audit/)
├── kaggle_v5b2_gate.ipynb                # n100 gate (Kaggle)
├── kaggle_v5b2_n500_gate.ipynb           # n500 original-selector run
├── kaggle_v5b2_n500_selfix_confirm.ipynb # n500 selection-fix confirm (canonical)
├── kaggle_v5b2_t1_noaux.ipynb            # T1 no-aux ablation
├── kaggle_v5b2_t2t3.ipynb                # T2+T3 acc-by-k + latency
├── kaggle_v5b2_t4_seed123.ipynb          # T4 seed robustness
└── kaggle_v5b2_t4_seed456.ipynb          # T4 seed robustness
```

## Reproduce

### Option A — Verify numbers without rerunning (fastest)

Compare the tables above with the raw JSONs in [`v5b2_results/`](v5b2_results/):

```bash
python -c "import json; d=json.load(open('v5b2_results/hard10_loop_v5b2_4k_n500_summary.json')); print(d)"
python -c "import json; d=json.load(open('v5b2_results/hard10_loop_v5b2_4k_n100_summary.json')); print(d)"
```

### Option B — Rerun via Python script (no Kaggle)
See **[REPRODUCE.md](REPRODUCE.md)** (canonical local/Colab path):
```bash
pip install -r requirements.txt
python repro/reproduce_n100_gate.py --out_dir ./artifacts --n 100
```

### Option C — Rerun on Kaggle (T4, Internet ON)

**n100 gate (training + eval):**
1. Open https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2
2. Settings: **GPU T4**, **Internet ON** → Run All. Outputs go to `/kaggle/working/v5b2/results/...`.

**n500 confirm (selection-fix, canonical, eval-only):**
1. Open https://www.kaggle.com/code/ikramramadhan13/v5b2-latent-lfm2-n500-selfix-confirm
2. Attach the matching T4b kernel output as a data source (contains the selected checkpoint).
3. Settings: **GPU T4**, **Internet ON** → Run All.

(`kaggle_v5b2_n500_gate.ipynb` is the earlier original-selector n500 run; the 3-seed selection-fix multiseed table above is the canonical n500 reference. `multiseed_n500_3seed_summary.json` is the aggregate source of truth.)

### Notes for replication

- **Robustness checks:** n100 3-seed sweep (T4/T4b), n500 apple-to-apple controls (`mean_ablation`, `direct_finetuned`), and 3-seed n500 multiseed (selection-fix) are included (`multiseed_n500_3seed_summary.json`).
- **Historical reference (0.525, NOT fair):** frozen-loop v5a run from local research logs; used only as warm-start init and as the origin of the fixed gate threshold `0.555`, never as an apple-to-apple baseline. Fair comparator: `direct_finetuned` (0.285 n100 / 0.266 n500).
- **Environment:** Python 3.10+ with `torch`, `transformers`, `gdown` (see `requirements.txt`). Original reported runs: Kaggle T4.
- **Data/checkpoint download:** handled by script/notebook via public `gdown` links (Internet required).
- **Compute note:** n500 full eval is slow (hours on T4) because it scores 1000 variants across ablations.

## Evaluation Protocol (gate)

Behavioral/causal gate (pre-registered style): `full > 0.555` (fixed threshold; historical origin from v5a, not a fair baseline), `full - noloop >= 0.05`, `zero < 0.05`.  
Diagnostic (reported separately): `node_acc >= 0.10`.  
Rule used: n100 first; n500 only as confirm after n100 behavioral/causal pass. No GSM8K.

## Scope and Current Boundaries

- Focused validation on 1 task (synthetic hard 10-hop ProsQA) and 1 model (LFM2-350M); broader data mixture and general benchmarks are planned.
- Selection-fix stabilizes n100 across 3 seeds (+0.157±0.038). Canonical 3-seed n500 multiseed (selection-fix) is complete: `full 0.581±0.015`, `noloop 0.474±0.066`, `gap +0.107±0.081` (direction 3/3; seed456 gap +0.045 misses 0.05). Apple-to-apple n500 controls complete (`mean 0.000`, `direct_finetuned 0.266`).
- Fixed k=10 measures ~16.7x noloop on T4; adaptive halting is planned to allocate depth on demand.
- The linear probe covers one readout position and does not capture nonlinear/distributed state; representational analysis remains open.
- Not peer-reviewed (technical report / proof-of-concept).

## Future Work

- **Adaptive halting:** stop the loop when the answer stabilizes or a confidence margin is reached, motivated by accuracy saturating around k=4–6; a training-free gate is the first low-cost test, followed by a lightweight learned halting head.
- **Gated residual state:** minimal Highway/GRU-style gate `s_t = g·cand + (1−g)·s_{t−1}` over a persistent residual stream across iterations, so multi-hop evidence is carried forward rather than overwritten (one-factor n100 → n500).
- **Test-time memory (directional, not yet evaluated here):** looped depth manipulates reasoning but does not add knowledge capacity (Ouro §6.1). [Titans](https://arxiv.org/abs/2501.00663) / MIRAS introduce fast-weight neural memory with surprise-driven updates and adaptive forgetting; [Titan-Llama](https://arxiv.org/abs/2610.19210) retrofits such a module onto a pre-trained small LLM with a frozen backbone and read gate. Staged path after gated residual: small Titans-like memory → NMM retrofit. Test-time memory needs write gating and user confirmation before sensitive actions (memory-poisoning risk).
- **Broader validation & usability:** finalize n500 multi-seed with per-seed selection-fix, modest data mixture + QA/math retention checks, and lightweight calibration/formatting.

## Citation

> **DOI status:** n500 3-seed selection-fix is locked and tag `v0.1-poc` is pushed; **no Zenodo DOI is claimed yet** (draft not published). Cite the GitHub repository below for now, and replace this entry with the DOI-bearing version once the Zenodo record is published.

```bibtex
@misc{ramadhan2026latentloop,
  author = {Ramadhan, Ikram},
  title = {Causal Behavioral Evidence for Inner-Block Latent Recurrence in LFM2-350M on Hard 10-Hop ProsQA},
  year = {2026},
  howpublished = {GitHub repository / technical report (not peer-reviewed; Zenodo DOI pending)},
  url = {https://github.com/IkramRamadhan08/-inner-block-latent-recurrence-lfm2}
}
```

## Acknowledgments

- Base model: [LiquidAI/LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M)
- ProsQA task/data source: [Coconut / ProsQA](https://github.com/facebookresearch/coconut) (Hao et al., 2024).
- Related work context: latent reasoning / looped-transformer literature (see paper references).

## License

- **Code / scripts / reproduction kit:** [Apache License 2.0](LICENSE) (Copyright 2026 Ikram Ramadhan). Includes an explicit patent grant and permits commercial/on-device use with attribution.
- **Paper / report text and figures:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (used for the Zenodo/arXiv preprint deposit; set `ZENODO_LICENSE=cc-by-4.0` in `submission/.env`).
- **Third-party assets:** no model weights or ProsQA dataset files are bundled here; `LiquidAI/LFM2-350M` and the ProsQA data from `facebookresearch/coconut` remain governed by their own upstream licenses. Check those licenses before redistributing any derived weights or packaged builds.
