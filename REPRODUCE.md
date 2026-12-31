# Reproduce (no Kaggle UI required)

This repo includes **plain Python scripts** so you can reproduce the core proof-of-concept without using the Kaggle web UI.

## What is public / auto-downloaded
- Hard 10-hop ProsQA data (public Google Drive folder, auto-downloaded by script): `1cu1gOwmaA_t0rQFSJxFvpFv24XHJ5liv`
- Prior warm-start checkpoint (public Google Drive folder, auto-downloaded): `1ndrIzBwYhMbl7YqS3HI-Mz8__BPZ5TBX`
- Base model: `LiquidAI/LFM2-350M` (downloaded by `transformers`)

**Initialization:** the public warm-start checkpoint supplies initial weights only; the reported gain comes from unfreezing layers 8–15 (`unfreeze_loop()` in `repro/v5b2_lib.py`) and training on hard 10-hop data. All reported comparisons evaluate `full / noloop / zero / mean_ablation` on the resulting checkpoint, plus a clean same-protocol separately finetuned `direct_finetuned` no-loop model (corrected control in `v5b2_results/direct_4k_clean/`; prior 0.266 was a wrong CoT checkpoint artifact).

No Kaggle account, no private dataset, no Kaggle kernel attachment is required for the n100 gate reproduction.

## 1) Environment
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Minimum packages: `torch`, `transformers`, `accelerate`, `sentencepiece`, `gdown`, `numpy` (see `requirements.txt`).

## 2) Reproduce the n100 causal gate (main claim)
Runs: download data+warm-start -> train v5b2 400 steps (unfrozen loop block, layers 8-15, k=10) -> selection-fix checkpoint sweep by full-probe answer acc on `HARD_VALID` (no test leakage; `node_acc` is diagnostic only) -> early-decode loss sweep -> `full/noloop/zero` eval on n=100.

```bash
python repro/reproduce_n100_gate.py --out_dir ./artifacts --n 100
```

Outputs (JSON): `./artifacts/v5b2/results/hard10_loop_v5b2_4k/`
- `hard10_loop_v5b2_4k_n100_full.json`
- `hard10_loop_v5b2_4k_n100_noloop.json`
- `hard10_loop_v5b2_4k_n100_zero.json`
- `hard10_loop_v5b2_4k_n100_summary.json` (gate verdict)
- `hard10_loop_v5b2_4k_ckpt_sweep_selfix.json`
- `hard10_loop_v5b2_4k_early_decode_loss.json`

Reference numbers (reported): `full=0.615, noloop=0.415, zero=0.0` (same checkpoint). Historical screening rule: `full > 0.555` (fixed threshold from the original experiment log), `full-noloop >= 0.05`, `zero < 0.05` (not a statistical significance test).

> Note: training is stochastic (single seed=42 by default). Small variance is expected; the causal direction (full > noloop, zero collapsed) is the key check. Multi-seed n100 and canonical 3-seed n500 selection-fix confirmations are frozen in `v5b2_results/` (see `multiseed_n500_3seed_summary.json`).

## 3) Eval-only (use an existing checkpoint)
```bash
python repro/reproduce_n100_gate.py --out_dir ./artifacts --eval_only --ckpt ./artifacts/v5b2/checkpoints/hard10_loop_v5b2_4k/k10/step0400.pt --n 100
```

## 4) Verify without running training
Frozen reference outputs are committed under `v5b2_results/` (24 JSON files, plus 3 quarantined in `audit/`). These are the source of truth for the numbers reported in the paper/README:
- n100 gate: `hard10_loop_v5b2_4k_n100_{full,noloop,zero,summary}.json`
- n500 confirm (selection-fix): `hard10_loop_v5b2_4k_n500_selfix_{full,noloop,zero,summary}.json`
- n500 apple-to-apple controls (GPU eval-only, same checkpoint/splits): `hard10_loop_v5b2_4k_n500_apple2apple_{mean,direct_finetuned,fast_summary}.json` (legacy `direct_finetuned` file is the invalid 0.266 artifact; corrected clean control: `direct_4k_clean/results/direct_4k_clean/direct_4k_clean_n500.json`).
- selection-fix 3 seeds (n100): `hard10_loop_v5b2_4k_t4b_{seed42,seed123,seed456}_selfix_summary.json`
- depth/latency (T2+T3): `hard10_loop_v5b2_4k_t2t3_acc_latency_n100.json`
- no-aux ablation (T1): `hard10_loop_v5b2_4k_noaux_n100_summary.json`

`v5b2_results/audit/` holds a quarantined seed42 n500 run that used the wrong checkpoint (`step0200` instead of the selection-fix `step0400`); **do not cite those numbers** (see `audit/README.md`).

## 5) Kaggle notebooks (optional, same logic)
The `kaggle_v5b2_*.ipynb` notebooks contain the same logic and were used for the reported Kaggle T4 runs. They remain available for convenience, but **Kaggle is not required** now that `repro/` scripts exist.

Canonical n500 multiseed (3-seed selection-fix, final PoC): `v5b2-multiseed-n500-seed{42,123,456}-gpu` (aggregate `v5b2_results/multiseed_n500_3seed_summary.json`); the earlier single-seed confirm notebook is `kaggle_v5b2_n500_selfix_confirm.ipynb` (seed123, step0200).

For n500 apple-to-apple / multiseed eval-only on GPU (`enable_gpu=true`, same checkpoints and splits, **no retrain**), use `v5b2-apple2apple-n500-gpu` and `v5b2-multiseed-n500-seed{42,123,456}-gpu`. **Important:** the per-seed selection-fix checkpoint differs — `seed42 -> step0400`, `seed123 -> step0200`, `seed456 -> step0300`; hardcoding `BEST_STEP=200` for all seeds produces an invalid `noloop` measurement.

## Notes / scope
- This is a proof-of-concept reproduction path (1 task, 1 model, hard 10-hop ProsQA).
- The script uses the same public data/checkpoint links and the same v5b2 mechanism as the notebooks.
- For exact reported numbers, see `v5b2_results/` and the paper (`paper/lfm2_looped_latent_hard10_v5b2.pdf`).
