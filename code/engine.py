"""Standalone inference + evaluation engine for the v5b2 latent-recurrence checkpoint.

Ready-to-use package for:
    eightttttt/inner-block-latent-recurrence-lfm2
    checkpoints/seed123_selfix_k10_step0200.pt

Mechanism (canonical v5b2):
    Base: LiquidAI/LFM2-350M (layers 0..15)
    After the standard prompt pass through layers 0..7, the hidden-state sequence is
    iterated K times through layers 8..15 (shared parameters, NO token re-embedding,
    NO appended latent tokens), then finished through layer 16 and lm_head.
    Greedy decode, max_new=32 by default.

Ablations (same checkpoint):
    full   : K iterations of layers 8..15
    noloop : single pass through layers 8..15 (K ignored)
    zero   : loop input hidden state zeroed before layers 8..15

Usage:
    from engine import load_engine, generate, evaluate
    eng = load_engine()                 # downloads checkpoint from HF automatically
    print(generate(eng, "Maya is a blorpus. ... Is Maya a zumpus or a grompus?"))
    res = evaluate(eng, examples, n=20, k=10, ablate="full")
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ID = "eightttttt/inner-block-latent-recurrence-lfm2"
CKPT_FILENAME = "checkpoints/seed123_selfix_k10_step0200.pt"
BASE_MODEL = "LiquidAI/LFM2-350M"
MAX_PREFIX = 1400
MAX_NEW = 32

# Canonical prompt / scoring helpers (verbatim from repro/prosqa_proto.py)
def prosqa_prompt(q: str, tokenizer) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
    return "Question: " + q + "\nAnswer:"


def swap_prosqa_question(ex: dict) -> str:
    """Swap the two candidates in the final 'Is A a X or Y?' sentence."""
    q = ex["question"]
    m = re.search(r"Is\s+([A-Za-z]+)\s+an?\s+([a-z]+)\s+or\s+([a-z]+)\?", q, re.I)
    if not m:
        return q
    return q[:m.start()] + f"Is {m.group(1)} a {m.group(3)} or {m.group(2)}?" + q[m.end():]


def norm_answer(s: str) -> str:
    s = (s or "").strip()
    m = re.findall(r"([A-Za-z]+)\s+is\s+an?\s+([a-z]+)", s, re.I)
    if m:
        return f"{m[-1][0].lower()} is a {m[-1][1].lower()}."
    return s.lower().strip()


def target_key(ex: dict) -> str:
    return norm_answer(ex["answer"])


class LoopedLatentEngineV5B(nn.Module):
    """Inner-block latent recurrence wrapper around LFM2-350M (inference / eval)."""

    def __init__(self, base_model, loop_start: int = 8, loop_end: int = 15, n_symbols: int = 100):
        super().__init__()
        self.model = base_model
        self.emb = base_model.get_input_embeddings()
        self.layers = base_model.model.layers
        self.norm = base_model.model.embedding_norm
        self.lm_head = base_model.lm_head
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.hidden_size = base_model.config.hidden_size
        self.node_head = nn.Linear(self.hidden_size, int(n_symbols))
        self.rotary = None
        for name, module in base_model.model.named_modules():
            if "rotary" in name.lower() or "rope" in name.lower():
                self.rotary = module
                break

    def _get_pos(self, hidden_states, position_ids=None):
        if self.rotary is None:
            return None
        b, s, _ = hidden_states.shape
        dev = hidden_states.device
        if position_ids is None:
            position_ids = torch.arange(s, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1)
        try:
            cos, sin = self.rotary(hidden_states, position_ids)
            return (cos, sin)
        except Exception:
            return None

    @staticmethod
    def _run_layers(h, layers, position_embeddings=None, position_ids=None):
        for layer in layers:
            try:
                h = layer(h, position_embeddings=position_embeddings, position_ids=position_ids)
            except TypeError:
                try:
                    h = layer(h, position_embeddings=position_embeddings)
                except TypeError:
                    h = layer(h)
        return h

    def _forward_hidden(self, input_ids, k: int = 10, ablate: str = "none"):
        h = self.emb(input_ids)
        b, s, _ = h.shape
        dev = h.device
        pos_ids = torch.arange(s, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1)
        pos = self._get_pos(h, pos_ids)
        h = self._run_layers(h, self.layers[:self.loop_start], pos, pos_ids)
        loop_layers = self.layers[self.loop_start:self.loop_end + 1]
        ablate = str(ablate).lower()
        if ablate == "zero":
            h = torch.zeros_like(h)
        elif ablate == "noloop":
            h = self._run_layers(h, loop_layers, pos, pos_ids)
        else:
            for _ in range(int(k)):
                h = self._run_layers(h, loop_layers, pos, pos_ids)
        if self.loop_end + 1 < len(self.layers):
            h = self._run_layers(h, self.layers[self.loop_end + 1:], pos, pos_ids)
        return self.norm(h)

    @torch.no_grad()
    def generate(self, prefix_ids, k: int = 10, max_new: int = MAX_NEW, ablate: str = "none",
                 tokenizer=None) -> str:
        self.model.eval()
        ids = prefix_ids.clone()
        for _ in range(int(max_new)):
            h = self._forward_hidden(ids, k=k, ablate=ablate)
            nxt = self.lm_head(h)[:, -1, :].argmax(-1, keepdim=True)
            tok = int(nxt.item())
            if tokenizer is not None and tok == tokenizer.eos_token_id:
                break
            ids = torch.cat([ids, nxt], dim=1)
        gen = ids[0, prefix_ids.shape[1]:].tolist()
        return tokenizer.decode(gen, skip_special_tokens=True)

    @torch.no_grad()
    def answer_nll(self, prefix_ids, suffix_ids, k: int = 10, ablate: str = "none") -> float:
        """Teacher-forced answer NLL after k loop passes (early-decode depth diagnostic)."""
        input_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
        h = self._forward_hidden(input_ids, k=k, ablate=ablate)
        logits = self.lm_head(h)
        labels = torch.full((input_ids.shape[0], input_ids.shape[1]), -100,
                            dtype=torch.long, device=input_ids.device)
        labels[:, prefix_ids.shape[1]:] = suffix_ids
        return float(F.cross_entropy(logits[:, :-1, :].contiguous().view(-1, logits.size(-1)),
                                     labels[:, 1:].contiguous().view(-1), ignore_index=-100).item())


def load_engine(
    repo_id: str = REPO_ID,
    ckpt_filename: str = CKPT_FILENAME,
    base_model: str = BASE_MODEL,
    device: str | None = None,
    local_ckpt: str | None = None,
):
    """Load base LFM2-350M + canonical v5b2 checkpoint; returns (engine, tokenizer)."""
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model, torch_dtype=torch.float32, trust_remote_code=True, device_map=None
    )
    base.config.use_cache = False
    base.eval()

    if local_ckpt and os.path.exists(local_ckpt):
        ckpt_path = local_ckpt
    else:
        from huggingface_hub import hf_hub_download
        ckpt_path = hf_hub_download(repo_id=repo_id, filename=ckpt_filename)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["engine"]
    cfg = ck.get("cfg", {}) or {}
    n_sym = int(cfg.get("n_symbols", sd.get("node_head.weight", torch.empty(100, 1024)).shape[0]))
    eng = LoopedLatentEngineV5B(base, loop_start=cfg.get("loop_start", 8),
                                loop_end=cfg.get("loop_end", 15), n_symbols=n_sym)
    target = eng.state_dict()
    loadable = {n: v for n, v in sd.items() if n in target and target[n].shape == v.shape}
    eng.load_state_dict(loadable, strict=False)
    eng.to(device).eval()
    print(f"loaded {os.path.basename(ckpt_path)} step={ck.get('step')} "
          f"loaded={len(loadable)}/{len(target)} device={device}", flush=True)
    return eng, tok


def _prefix_ids(question: str, tok, device) -> torch.Tensor:
    ids = tok(prosqa_prompt(question, tok), add_special_tokens=False)["input_ids"][-MAX_PREFIX:]
    return torch.tensor([ids], dtype=torch.long, device=device)


@torch.no_grad()
def generate(eng, tok, question: str, k: int = 10, max_new: int = MAX_NEW,
             ablate: str = "none") -> str:
    """One-prompt interactive generation (no dataset needed)."""
    return eng.generate(_prefix_ids(question, tok, next(eng.parameters()).device),
                        k=k, max_new=max_new, ablate=ablate, tokenizer=tok)


@torch.no_grad()
def evaluate(eng, tok, examples: list[dict], n: int = 20, k: int = 10,
             order: str = "both", ablate: str = "none", max_new: int = MAX_NEW,
             verbose: bool = True) -> dict[str, Any]:
    """Balanced orig/swap greedy accuracy, matching the canonical v5b2 protocol."""
    n = min(int(n), len(examples))
    dev = next(eng.parameters()).device
    variants = []
    for ex in examples[:n]:
        if order in ("both", "orig"):
            variants.append((ex, ex["question"], "orig"))
        if order in ("both", "swap"):
            variants.append((ex, swap_prosqa_question(ex), "swap"))
    rows = []
    tok_sum = 0
    trunc = 0
    t0 = time.time()
    for i, (ex, q, which) in enumerate(variants):
        text = eng.generate(_prefix_ids(q, tok, dev), k=k, max_new=max_new,
                            ablate=ablate, tokenizer=tok)
        ntok = len(tok(text, add_special_tokens=False)["input_ids"])
        if ntok >= max_new:
            trunc += 1
        ok = norm_answer(text) == target_key(ex)
        tok_sum += ntok
        rows.append({"i": i, "which": which, "target": ex["answer"],
                     "pred": norm_answer(text), "ok": ok, "out": text})
        if verbose and (i + 1) % 50 == 0:
            print(f"{ablate} k={k} {i+1}/{len(variants)} acc="
                  f"{sum(r['ok'] for r in rows)/(i+1):.3f}", flush=True)

    def acc_for(w):
        d = [r for r in rows if r["which"] == w]
        return round(sum(r["ok"] for r in d) / len(d), 5) if d else None

    return {"acc": round(sum(r["ok"] for r in rows) / max(1, len(rows)), 5),
            "acc_orig": acc_for("orig"), "acc_swap": acc_for("swap"),
            "n": len(rows), "n_examples": n, "k": k, "ablate": ablate,
            "avg_tokens": round(tok_sum / max(1, len(rows)), 2),
            "truncated": trunc, "sec": round(time.time() - t0, 1),
            "details": rows}


@torch.no_grad()
def nll_sweep(eng, tok, examples: list[dict], ks=(0, 2, 4, 6, 8, 10), n: int = 20) -> dict[str, float]:
    """Answer NLL after k loop passes (k=0 is noloop-equivalent single pass)."""
    dev = next(eng.parameters()).device
    out = {}
    for kk in ks:
        losses = []
        for ex in examples[:int(n)]:
            suffix = " " + (ex["answer"] if str(ex["answer"]).lower().startswith("the answer")
                            else f"The answer is {ex['answer']}")
            s_ids = tok(suffix, add_special_tokens=False)["input_ids"]
            if len(s_ids) < 2:
                continue
            losses.append(eng.answer_nll(_prefix_ids(ex["question"], tok, dev),
                                         torch.tensor([s_ids], dtype=torch.long, device=dev), k=int(kk)))
        out[str(int(kk))] = round(sum(losses) / max(1, len(losses)), 5)
    return out
