#!/usr/bin/env python3
"""v6 Track A: training-free adaptive halting (experimental).

Stage 0 scaffold. Does NOT modify v5b2 canonical code/results.

Modes (intended):
  - precompute : (GPU/Kaggle) run one instrumented pass to k=10 per example and
                 save per-step signals + greedy answer lookup for k in {2,4,6,8,10}.
  - sweep      : (CPU/local) sweep thresholds on HARD_VALID lookup/signals (no GPU).
  - eval       : (CPU/local) score one frozen policy on HARD_TEST lookup.

IMPORTANT guardrails:
  - Tune thresholds ONLY on HARD_VALID. HARD_TEST is evaluation-only.
  - Gold-answer NLL is diagnostic only, NEVER a halting signal.
  - Latency claims require re-measurement; this script reports E[k] / k hist.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path

K_MAX_DEFAULT = 10
K_MIN_DEFAULT = 2
K_SET_DEFAULT = [2, 4, 6, 8, 10]


# ------------------------- pure utilities -------------------------

def load_jsonl_or_json(path: str):
    with open(path, encoding="utf-8") as f:
        text = f.read().strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            if obj and isinstance(obj[0], list):
                obj = obj[0]
            return obj
        if isinstance(obj, dict):
            return [obj]
    except Exception:
        pass
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def norm_answer(text: str) -> str:
    # keep aligned with v5b2 eval normalization used in results; conservative fallback
    t = str(text).strip().lower()
    t = t.replace("\n", " ")
    # extract "the answer is ..." tail when present
    m = None
    for pat in (r"the answer is\s*([^\.!\n]+)", r"answer\s*:\s*([^\.!\n]+)"):
        m = __import__("re").search(pat, t)
        if m:
            t = m.group(1).strip()
            break
    return " ".join(t.split())


def target_key(ex: dict) -> str:
    ans = ex.get("answer", ex.get("label", ""))
    return norm_answer(ans)


# ------------------------- signal math (offline) -------------------------

def kl_from_logits(logits_p, logits_q):
    # logits_*: lists of floats (same vocab slice) or full logits; compute KL(p||q)
    # For offline use we expect precomputed scalar kl per step; this is a fallback.
    import numpy as np

    p = np.asarray(logits_p, dtype=np.float64)
    q = np.asarray(logits_q, dtype=np.float64)
    p = p - p.max(); q = q - q.max()
    p = np.exp(p); p /= p.sum()
    q = np.exp(q); q /= q.sum()
    return float((p * (np.log(p + 1e-12) - np.log(q + 1e-12))).sum())


def should_halt_kl(kl_series, t, tau, m=1):
    # stop when KL(p_t||p_{t-1}) < tau for m consecutive steps (t is 1-based loop step)
    if t < 2:
        return False
    window = kl_series[max(0, t - m):t]  # kl_series indexed by step-1 for step t>=2
    return len(window) == m and all(v < tau for v in window)


def should_halt_delta(delta_series, t, tau, m=1):
    # delta_series[t-1] = ||H_t - H_{t-1}|| / ||H_{t-1}|| for step t>=1
    if t < 1:
        return False
    window = delta_series[max(0, t - m):t]
    return len(window) == m and all(v < tau for v in window)


def should_halt_margin(margin_series, t, tau, m=1):
    # margin_series[t-1] = p(top1)-p(top2) at step t
    if t < 1:
        return False
    window = margin_series[max(0, t - m):t]
    return len(window) == m and all(v >= tau for v in window)


def choose_k_for_example(signals, signal_name, tau, m, k_min=K_MIN_DEFAULT, k_max=K_MAX_DEFAULT):
    # signals: dict with keys like 'kl' (len k_max-1), 'delta_norm' (len k_max), 'margin' (len k_max)
    for t in range(max(1, k_min), k_max + 1):
        if signal_name == "kl":
            kl = signals.get("kl", [])
            if should_halt_kl(kl, t, tau=tau, m=m):
                return t
        elif signal_name == "delta":
            d = signals.get("delta_norm", [])
            if should_halt_delta(d, t, tau=tau, m=m):
                return t
        elif signal_name == "margin":
            mg = signals.get("margin", [])
            if should_halt_margin(mg, t, tau=tau, m=m):
                return t
        elif signal_name == "fixed":
            return int(tau)  # tau carries fixed k
        else:
            raise ValueError(f"unknown signal: {signal_name}")
    return k_max


# ------------------------- scoring from lookup -------------------------

def score_policy(lookup, signals_by_id, signal_name, tau, m, k_min=K_MIN_DEFAULT, k_max=K_MAX_DEFAULT):
    # lookup[example_id][str(k)] = {"pred":..., "ok":bool, "which":"orig/swap"} OR list of rows
    # signals_by_id[example_id] = signals dict
    rows = []
    for ex_id, by_k in lookup.items():
        sig = signals_by_id.get(ex_id, {})
        k = choose_k_for_example(sig, signal_name, tau, m, k_min=k_min, k_max=k_max)
        # snap to available k in lookup (smallest >= k)
        avail = sorted(int(x) for x in by_k.keys())
        chosen = None
        for a in avail:
            if a >= k:
                chosen = a
                break
        if chosen is None:
            chosen = avail[-1]
        rec = by_k[str(chosen)]
        ok = rec["ok"] if isinstance(rec, dict) else None
        which = rec.get("which") if isinstance(rec, dict) else None
        rows.append({"id": ex_id, "k": chosen, "ok": ok, "which": which})
    n = len(rows)
    acc = sum(r["ok"] for r in rows) / max(1, n)
    e_k = sum(r["k"] for r in rows) / max(1, n)
    def acc_for(w):
        d = [r for r in rows if r.get("which") == w]
        return (sum(r["ok"] for r in d) / len(d)) if d else None
    hist = {}
    for r in rows:
        hist[str(r["k"])] = hist.get(str(r["k"]), 0) + 1
    return {
        "acc": round(acc, 5), "acc_orig": acc_for("orig"), "acc_swap": acc_for("swap"),
        "n": n, "E_k": round(e_k, 4), "k_hist": hist,
        "signal": signal_name, "tau": tau, "m": m, "k_min": k_min, "k_max": k_max,
    }


def random_k_policy(lookup, e_k_target, seed=0, k_choices=K_SET_DEFAULT):
    # sample k per example from choices so empirical mean is near e_k_target
    rng = random.Random(seed)
    # simple: choose distribution over choices with desired mean via two-point mix
    choices = sorted(k_choices)
    rows = []
    # find nearest two-point mixture
    lo = max([k for k in choices if k <= e_k_target], default=choices[0])
    hi = min([k for k in choices if k >= e_k_target], default=choices[-1])
    p_hi = 0.0 if hi == lo else (e_k_target - lo) / (hi - lo)
    for ex_id, by_k in lookup.items():
        k = hi if rng.random() < p_hi else lo
        avail = sorted(int(x) for x in by_k.keys())
        chosen = min(avail, key=lambda a: abs(a - k))
        rec = by_k[str(chosen)]
        rows.append({"id": ex_id, "k": chosen, "ok": rec["ok"], "which": rec.get("which")})
    n = len(rows)
    acc = sum(r["ok"] for r in rows) / max(1, n)
    e_k = sum(r["k"] for r in rows) / max(1, n)
    return {"acc": round(acc, 5), "E_k": round(e_k, 4), "n": n, "policy": "random_k",
            "target_E_k": e_k_target, "choices": choices, "seed": seed}


# ------------------------- sweep -------------------------

def sweep_thresholds(lookup, signals_by_id, signal_name, grid, m_values=(1, 2), k_min=K_MIN_DEFAULT, k_max=K_MAX_DEFAULT):
    out = []
    for m in m_values:
        for tau in grid:
            out.append(score_policy(lookup, signals_by_id, signal_name, tau, m, k_min, k_max))
    # sort by acc desc then E_k asc
    out.sort(key=lambda r: (-r["acc"], r["E_k"]))
    return out


def default_grid(signal_name):
    if signal_name == "kl":
        return [1e-5, 5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 5e-3, 1e-2, 2e-2]
    if signal_name == "delta":
        return [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    if signal_name == "margin":
        return [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    return []


# ------------------------- GPU precompute (Kaggle) -------------------------

def run_precompute(args):
    """Precompute per-step signals + greedy lookup. Requires torch/transformers/model+ckpt.

    This function intentionally imports v5b2_lib/reproduce_n100_gate pieces at runtime
    so this file stays syntax-checkable on CPU-only machines.
    """
    raise NotImplementedError(
        "Stage 0 scaffold: precompute requires GPU runtime. "
        "Next stage: wire this to v5b2_lib engine._forward_hidden + generate() on Kaggle, "
        "saving signals and k-lookup JSON. Do not tune on HARD_TEST."
    )


# ------------------------- CLI -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["precompute", "sweep", "eval", "info"], default="info")
    ap.add_argument("--lookup", help="JSON: {example_id: {k: {ok, which, pred}}}")
    ap.add_argument("--signals", help="JSON: {example_id: {kl:[...], delta_norm:[...], margin:[...]}}")
    ap.add_argument("--signal", default="kl", choices=["kl", "delta", "margin", "fixed"])
    ap.add_argument("--tau", type=float, default=5e-4)
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--k-min", type=int, default=K_MIN_DEFAULT)
    ap.add_argument("--k-max", type=int, default=K_MAX_DEFAULT)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.mode == "info":
        print("v6 adaptive halting scaffold")
        print("signals:", ["kl", "delta", "margin", "fixed"])
        print("default grids:", {s: default_grid(s) for s in ["kl", "delta", "margin"]})
        print("guardrail: tune on HARD_VALID only; HARD_TEST eval-only")
        return

    if args.mode == "precompute":
        run_precompute(args)
        return

    if not args.lookup or not args.signals:
        raise SystemExit("--lookup and --signals are required for sweep/eval")

    lookup = json.loads(Path(args.lookup).read_text(encoding="utf-8"))
    signals = json.loads(Path(args.signals).read_text(encoding="utf-8"))

    if args.mode == "sweep":
        grid = default_grid(args.signal)
        rows = sweep_thresholds(lookup, signals, args.signal, grid, m_values=(1, 2), k_min=args.k_min, k_max=args.k_max)
        # add fixed baselines if present
        baselines = []
        for k in K_SET_DEFAULT:
            if all(str(k) in v for v in lookup.values()):
                baselines.append(score_policy(lookup, {k: {} for k in lookup}, "fixed", tau=k, m=1, k_min=k, k_max=k))
        out = {"mode": "sweep", "signal": args.signal, "grid": grid, "rows": rows[:50], "baselines_fixed": baselines}
    else:
        out = {"mode": "eval", "policy": score_policy(lookup, signals, args.signal, args.tau, args.m, args.k_min, args.k_max)}

    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print("saved", args.out)
    else:
        print(text)


if __name__ == "__main__":
    main()
