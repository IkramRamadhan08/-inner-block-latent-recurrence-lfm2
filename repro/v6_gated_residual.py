#!/usr/bin/env python3
"""v6 Track B: gated residual state over inner-block latent recurrence (experimental).

Stage 0 scaffold. Does NOT modify v5b2 canonical code/results.

Design (one factor): modulate the loop update with a learned gate
    Δ_t = F_{8:15}(H_{t-1}) - H_{t-1}
    g_t = σ(W_g · RMSNorm([H_{t-1}; Δ_t]) + b_g)   # scalar or per-channel
    H_t = H_{t-1} + g_t ⊙ Δ_t

Init b_g=+2.0, W_g~N(0,0.01^2) => near-identity at start (warm-start friendly).
LFM2 conv cache is NOT modified (gate acts on residual stream H only).

Ablations (one per run): G0 identity (g=1), G1 scalar, G2 per-channel, G3 persistent s_t, G-ctrl g=0.
Selection: full-probe answer acc on HARD_VALID (selection-fix). Node acc diagnostic only.
"""
from __future__ import annotations

import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm1D(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: [..., dim]
        norm = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


class ResidualGate(nn.Module):
    def __init__(self, hidden_size, mode="per_channel", init_bias=2.0):
        super().__init__()
        assert mode in ("identity", "zero", "scalar", "per_channel")
        self.mode = mode
        self.hidden_size = hidden_size
        if mode in ("scalar", "per_channel"):
            out = 1 if mode == "scalar" else hidden_size
            self.norm = RMSNorm1D(hidden_size * 2)
            self.proj = nn.Linear(hidden_size * 2, out)
            nn.init.normal_(self.proj.weight, mean=0.0, std=0.01)
            nn.init.constant_(self.proj.bias, float(init_bias))

    def forward(self, h_prev, delta):
        # h_prev, delta: [B,S,D]
        if self.mode == "identity":
            return torch.ones_like(h_prev)
        if self.mode == "zero":
            return torch.zeros_like(h_prev)
        x = torch.cat([h_prev, delta], dim=-1)
        g = torch.sigmoid(self.proj(self.norm(x)))  # [B,S,1] or [B,S,D]
        if self.mode == "scalar":
            g = g.expand_as(h_prev)
        return g


class GatedLoopedLatentEngineV6(nn.Module):
    """v5b2-compatible engine with a gated residual loop update.

    Expects the same base_model shape/attrs as v5b2 LoopedLatentEngineV5B.
    """

    def __init__(self, base_model, loop_start=8, loop_end=15, n_symbols=0,
                 gate_mode="per_channel", gate_init_bias=2.0):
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
        self.gate = ResidualGate(self.hidden_size, mode=gate_mode, init_bias=gate_init_bias)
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

    def _run_layers(self, h, layers, position_embeddings=None, position_ids=None, attention_mask=None):
        for layer in layers:
            try:
                h = layer(h, position_embeddings=position_embeddings, attention_mask=attention_mask,
                          position_ids=position_ids)
            except TypeError:
                try:
                    h = layer(h, position_embeddings=position_embeddings, attention_mask=attention_mask)
                except TypeError:
                    h = layer(h, position_embeddings=position_embeddings)
        return h

    def _forward_hidden(self, input_ids, k, collect_traj=False, ablate="none", traj_pos=None, collect_gate=False):
        h = self.emb(input_ids)
        b, s, _ = h.shape
        dev = h.device
        tp = int(traj_pos) if traj_pos is not None else s - 1
        pos_ids = torch.arange(s, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1)
        pos = self._get_pos(h, pos_ids)
        h = self._run_layers(h, self.layers[:self.loop_start], position_embeddings=pos, position_ids=pos_ids)
        traj = []
        gate_stats = []

        def _run_loop(h_in):
            return self._run_layers(h_in, self.layers[self.loop_start:self.loop_end + 1],
                                    position_embeddings=pos, position_ids=pos_ids)

        if ablate == "zero":
            h = torch.zeros_like(h)
            for _ in range(int(k)):
                traj.append(h[:, tp, :])
            traj_t = torch.stack(traj, dim=1) if (collect_traj and traj) else None
            if self.loop_end + 1 < len(self.layers):
                h = self._run_layers(h, self.layers[self.loop_end + 1:], position_embeddings=pos, position_ids=pos_ids)
            return self.norm(h), traj_t, gate_stats

        if ablate == "noloop":
            h = _run_loop(h)
            traj.append(h[:, tp, :])
            traj_t = torch.stack(traj, dim=1) if (collect_traj and traj) else None
            if self.loop_end + 1 < len(self.layers):
                h = self._run_layers(h, self.layers[self.loop_end + 1:], position_embeddings=pos, position_ids=pos_ids)
            return self.norm(h), traj_t, gate_stats

        first_h = None
        for step_i in range(int(k)):
            def _loop_fn(h_in):
                return _run_loop(h_in)
            h_new = checkpoint(_loop_fn, h, use_reentrant=False) if torch.is_grad_enabled() else _loop_fn(h)
            delta = h_new - h
            g = self.gate(h, delta)
            h = h + g * delta
            if step_i == 0:
                first_h = h
            traj.append(h[:, tp, :])
            if collect_gate:
                with torch.no_grad():
                    gg = g[:, tp, :].detach().float()
                    gate_stats.append({
                        "t": step_i + 1,
                        "mean": float(gg.mean().item()),
                        "std": float(gg.std(unbiased=False).item()),
                        "frac_lt_0_1": float((gg < 0.1).float().mean().item()),
                        "frac_gt_0_9": float((gg > 0.9).float().mean().item()),
                    })
        if ablate == "shuffle" and first_h is not None:
            h = first_h
        traj_t = torch.stack(traj, dim=1) if (collect_traj and traj) else None
        if self.loop_end + 1 < len(self.layers):
            h = self._run_layers(h, self.layers[self.loop_end + 1:], position_embeddings=pos, position_ids=pos_ids)
        return self.norm(h), traj_t, gate_stats

    def forward(self, prefix_ids, suffix_ids, k, collect_traj=False, ablate="none", collect_gate=False):
        input_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
        h, traj, gate_stats = self._forward_hidden(
            input_ids, k, collect_traj=collect_traj, ablate=ablate,
            traj_pos=prefix_ids.shape[1] - 1, collect_gate=collect_gate)
        logits = self.lm_head(h)
        labels = torch.full((input_ids.shape[0], input_ids.shape[1]), -100, dtype=torch.long, device=input_ids.device)
        labels[:, prefix_ids.shape[1]:] = suffix_ids
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return loss, traj, gate_stats

    @torch.no_grad()
    def generate(self, prefix_ids, k, max_new=32, ablate="none", eos_token_id=None):
        self.model.eval()
        ids = prefix_ids.clone()
        for _ in range(int(max_new)):
            h, _, _ = self._forward_hidden(ids, k, collect_traj=False, ablate=ablate)
            nxt = self.lm_head(h)[:, -1, :].argmax(-1, keepdim=True)
            tok = int(nxt.item())
            if eos_token_id is not None and tok == eos_token_id:
                break
            ids = torch.cat([ids, nxt], dim=1)
        return ids


def gate_summary(gate_stats_rows):
    # gate_stats_rows: list of per-example gate_stats lists
    if not gate_stats_rows:
        return None
    by_t = {}
    for rows in gate_stats_rows:
        for r in rows:
            by_t.setdefault(r["t"], []).append(r)
    out = {}
    for t, rs in sorted(by_t.items()):
        out[str(t)] = {k: round(sum(r[k] for r in rs) / len(rs), 6) for k in ("mean", "std", "frac_lt_0_1", "frac_gt_0_9")}
    means = [v["mean"] for v in out.values()]
    stds = [v["std"] for v in out.values()]
    out["_diagnostic"] = {
        "mean_of_means": round(sum(means) / len(means), 6),
        "mean_of_stds": round(sum(stds) / len(stds), 6),
        "degenerate_identity_like": (sum(means) / len(means) > 0.97 and sum(stds) / len(stds) < 0.02),
        "degenerate_collapsed": (sum(means) / len(means) < 0.03),
    }
    return out
