#!/usr/bin/env python3
"""Reproduce the v5b2 n100 causal gate (proof-of-concept) without Kaggle UI.

What this does (same as kaggle_v5b2_gate.ipynb):
  1. Downloads hard 10-hop ProsQA data + v5a warm-start checkpoint via public gdown links.
  2. Loads LiquidAI/LFM2-350M (base).
  3. Builds LoopedLatentEngineV5B (loop layers 8-15, k=10) and unfreezes the loop block.
  4. Trains 400 steps on hard10 train_4k (answer CE + node CE aux, NODE_W=0.5).
  5. Selection-fix: sweeps checkpoints by full-probe answer acc on HARD_VALID (no test leakage).
  6. Runs early-decode loss sweep and the n100 causal gate: full / noloop / zero.
  7. Writes JSON results under <out_dir>/v5b2/results/hard10_loop_v5b2_4k/.

Expected (reference, n100, selection-fix/T4b-style runs may differ slightly by seed):
  full ~0.615, noloop ~0.415, zero 0.000  (gate: full>0.555, gap>=0.05, zero<0.05)

Usage:
  python repro/reproduce_n100_gate.py --out_dir ./artifacts
  python repro/reproduce_n100_gate.py --out_dir ./artifacts --eval_only --ckpt path/to/step0400.pt
"""
import argparse, os, json, math, random, time, gc, re, glob, shutil, sys
from pathlib import Path

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out_dir', default='./artifacts', help='Working/output directory (replaces /kaggle/working)')
    ap.add_argument('--model', default='LiquidAI/LFM2-350M')
    ap.add_argument('--max_steps', type=int, default=400)
    ap.add_argument('--n', type=int, default=100, help='Eval examples per condition')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--eval_only', action='store_true', help='Skip training; evaluate an existing ckpt')
    ap.add_argument('--ckpt', default=None, help='Checkpoint to evaluate (required with --eval_only)')
    ap.add_argument('--warm_ckpt_dir', default=None, help='Optional local dir containing v5a warm-start latest.pt')
    ap.add_argument('--hard_dir', default=None, help='Optional local dir containing hard_prosqa_10hop json files')
    ap.add_argument('--device', default=None, help='cuda:0 / cpu (auto if omitted)')
    return ap.parse_args()

args = parse_args()

# ---- portable paths (replace Kaggle /kaggle/working) ----
WORK = os.path.abspath(args.out_dir)
os.makedirs(WORK, exist_ok=True)
CKPT_DIR = os.path.join(WORK, 'checkpoints')
LOG_DIR = os.path.join(WORK, 'logs')
CKPT_BASE = CKPT_DIR
RESULT_DIR = os.path.join(WORK, 'results')
for d in (CKPT_DIR, LOG_DIR, RESULT_DIR):
    os.makedirs(d, exist_ok=True)

SEED = args.seed
random.seed(SEED)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(SEED)
if args.device:
    DEVICE = torch.device(args.device)
else:
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
print('DEVICE=', DEVICE)
if DEVICE.type == 'cuda':
    print(torch.cuda.get_device_name(0))
    print('VRAM GB=', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2))

# ---- download data + warm-start checkpoint (public gdown links) ----
HARD_DRIVE = "https://drive.google.com/drive/folders/1cu1gOwmaA_t0rQFSJxFvpFv24XHJ5liv?usp=sharing"
CKPT_DRIVE = "https://drive.google.com/drive/folders/1ndrIzBwYhMbl7YqS3HI-Mz8__BPZ5TBX?usp=sharing"  # v5a k10 warm start
LOCAL_HARD = args.hard_dir or os.path.join(WORK, 'hard_prosqa_10hop')
LOCAL_CKPT_DIR = args.warm_ckpt_dir or os.path.join(WORK, 'hard10_loop_v5a_4k_k10')

def _gdown_folder(url, out):
    import gdown
    os.makedirs(out, exist_ok=True)
    gdown.download_folder(url, output=out, quiet=False, use_cookies=False)

if not os.path.exists(os.path.join(LOCAL_HARD, 'test.json')):
    print('Downloading hard ProsQA data...')
    _gdown_folder(HARD_DRIVE, LOCAL_HARD)
else:
    print('hard data already present:', LOCAL_HARD)

if not args.eval_only and not os.path.exists(os.path.join(LOCAL_CKPT_DIR, 'latest.pt')):
    print('Downloading v5a warm-start checkpoint...')
    _gdown_folder(CKPT_DRIVE, LOCAL_CKPT_DIR)
elif os.path.exists(os.path.join(LOCAL_CKPT_DIR, 'latest.pt')):
    print('warm-start checkpoint already present:', LOCAL_CKPT_DIR)

def find_one(name, root):
    hits = glob.glob(os.path.join(root, '**', name), recursive=True)
    return sorted(hits)[0] if hits else None

hard_test = find_one('test.json', LOCAL_HARD)
ckpt = find_one('latest.pt', LOCAL_CKPT_DIR) if not args.eval_only else args.ckpt
print('hard_test:', hard_test)
print('ckpt:', ckpt)
assert hard_test, 'test.json not found (check --hard_dir or gdown access)'
if not args.eval_only:
    assert ckpt, 'latest.pt warm-start not found (check --warm_ckpt_dir or gdown access)'
HARDDIR = os.path.dirname(hard_test)
CKPT = ckpt
PROSQA_DIR = os.path.join(WORK, 'prosqa_data')

# ---- load model ----
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL_NAME = args.model
print('loading tokenizer/model:', MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME, torch_dtype=torch.float32, trust_remote_code=True, device_map=None).to(DEVICE)
model.config.use_cache = False
try:
    model.gradient_checkpointing_enable()
except Exception as e:
    print('gradient_checkpointing_enable skipped:', e)
for p in model.parameters():
    p.requires_grad_(False)
print('model loaded')

BASE_STATE = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
def reset_model_prosqa():
    try:
        model.load_state_dict(BASE_STATE, strict=True)
    except RuntimeError as e:
        print('WARN: BASE_STATE reset skipped due to shape mismatch:', str(e).split('\n')[0])
        missing, unexpected = model.load_state_dict(BASE_STATE, strict=False)
        print('  loaded with strict=False missing=', len(missing), 'unexpected=', len(unexpected))
    model.config.use_cache = False
    if hasattr(model, 'gradient_checkpointing_disable'):
        model.gradient_checkpointing_disable()
    return model

# ---- load PROSQA_PROTO (defines prosqa_prompt, swap_prosqa_question, BOT/EOT/PAUSE etc.) ----
REPRO_DIR = Path(__file__).resolve().parent
proto_path = REPRO_DIR / 'prosqa_proto.py'
proto_src = proto_path.read_text(encoding='utf-8')
exec(compile(proto_src, str(proto_path), 'exec'), globals())
print('prosqa_proto loaded')

# ---- load hard 10-hop data ----
def load_jsonl(path):
    with open(path) as f:
        text = f.read().strip()
    if not text:
        return []
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            if len(obj) == 1 and isinstance(obj[0], list):
                obj = obj[0]
            return obj
        if isinstance(obj, dict):
            return [obj]
    except Exception:
        pass
    out = []
    for line in text.splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out

def _unwrap_records(xs):
    if isinstance(xs, list) and xs and isinstance(xs[0], list):
        xs = xs[0]
    return xs

HARD_TRAIN_2K = _unwrap_records(load_jsonl(os.path.join(HARDDIR, 'train_2k.json')))
HARD_TRAIN_4K = _unwrap_records(load_jsonl(os.path.join(HARDDIR, 'train_4k.json')))
HARD_VALID    = _unwrap_records(load_jsonl(os.path.join(HARDDIR, 'valid.json')))
HARD_TEST     = _unwrap_records(load_jsonl(os.path.join(HARDDIR, 'test.json')))
print('hard data:', len(HARD_TRAIN_2K), '2k |', len(HARD_TRAIN_4K), '4k |', len(HARD_VALID), 'valid |', len(HARD_TEST), 'test')
print('sample keys:', list(HARD_TEST[0].keys())[:8])

# ---- load v5b2 library ----
lib_path = REPRO_DIR / 'v5b2_lib.py'
lib_src = lib_path.read_text(encoding='utf-8')
exec(compile(lib_src, str(lib_path), 'exec'), globals())

# allow CLI overrides
K = int(args.k)
MAX_STEPS = int(args.max_steps)
HARD_HOP = int(args.k)

# ---- run ----
gc.collect()
if DEVICE.type == 'cuda':
    torch.cuda.empty_cache()
reset_model_prosqa()

engine = LoopedLatentEngineV5B(model, loop_start=8, loop_end=15, n_symbols=N_SYM).to(DEVICE)
print('engine ready: node_head', tuple(engine.node_head.weight.shape), flush=True)

if args.eval_only:
    assert args.ckpt, '--eval_only requires --ckpt'
    load_v5b2_ckpt(engine, args.ckpt)
    print('loaded ckpt for eval:', args.ckpt, flush=True)
else:
    unfreeze_loop(engine)   # otherwise the loop block is frozen and nothing is trained
    train_v5b2(engine, HARD_TRAIN_4K, k=K, max_steps=MAX_STEPS,
               lr=1e-5, grad_accum=4, save_every=SAVE_EVERY)
    # selection-fix: pick by full-probe answer acc on HARD_VALID (n=100, no test leakage).
    # node_acc is diagnostic only (~chance), never used as a selector or gate.
    sweep = []
    for st in [100, 200, 300, 400]:
        pth = os.path.join(CKPT_OUT_DIR, f'step{st:04d}.pt')
        if not os.path.exists(pth):
            continue
        load_v5b2_ckpt(engine, pth)
        res = eval_v5b2(engine, HARD_VALID, k=K, n=100, max_new=MAX_NEW,
                        ablate='none', label=f'selection-fix valid n100 step{st}')
        sweep.append({'step': st, 'valid_full_acc': res['acc'],
                      'valid_orig': res['acc_orig'], 'valid_swap': res['acc_swap'],
                      'avg_tokens': res['avg_tokens'], 'ckpt': pth})
        print('CKPT_SWEEP_SELFIX', sweep[-1], flush=True)
    save_result_v5b2('hard10_loop_v5b2_4k_ckpt_sweep_selfix.json',
                     {'selector': 'valid_full_probe_acc', 'sweep': sweep})
    best = max(sweep, key=lambda x: x['valid_full_acc']) if sweep else {
        'step': MAX_STEPS, 'valid_full_acc': None, 'ckpt': os.path.join(CKPT_OUT_DIR, 'latest.pt')}
    load_v5b2_ckpt(engine, best['ckpt'])
    print('BEST_CKPT', best, flush=True)

# cheap shortcut diagnostic: answer NLL vs loop depth
eds = early_decode_loss_sweep(engine, HARD_TEST, ks=(0, 2, 4, 6, 8, 10), n=min(args.n, 100))
save_result_v5b2('hard10_loop_v5b2_4k_early_decode_loss.json', eds)
print('EARLY_DECODE', eds['loss_by_k'], flush=True)

# n100 causal gate
gate = {}
for name, abl in [('noloop', 'noloop'), ('zero', 'zero'), ('full', 'none')]:
    res = eval_v5b2(engine, HARD_TEST, k=K, n=args.n, max_new=MAX_NEW,
                    ablate=abl, label=f'v5b2 n{args.n} {name}')
    save_result_v5b2(f'hard10_loop_v5b2_4k_n{args.n}_{name}.json', res)
    gate[name] = {kk: vv for kk, vv in res.items() if kk != 'details'}
    print(f'{name.upper()}_ACC', res['acc'], res['acc_orig'], res['acc_swap'], flush=True)

full = gate['full']['acc']
noloop = gate['noloop']['acc']
zero = gate['zero']['acc']
checks = {
    'full_gt_direct_3pp': bool(full > GATE_MIN_FULL),
    'gap_ge_5pp': bool((full - noloop) >= GATE_MIN_GAP),
    'zero_collapsed': bool(zero < 0.05),
}
summary = {
    'exp': EXP, 'n': args.n, 'gate_full_threshold': GATE_MIN_FULL,
    'full': full, 'noloop': noloop, 'zero': zero,
    'full_minus_noloop': round(full - noloop, 5),
    'checks': checks,
    'GATE': 'GREEN' if all(checks.values()) else 'RED',
    'note': 'Portable reproduction (no Kaggle UI), selection-fix by HARD_VALID full-probe acc. '
            'GATE_MIN_FULL is a fixed threshold (historical origin 0.525 from v5a), NOT a fair baseline; '
            'fair no-loop comparators are noloop (same ckpt) and direct_finetuned.',
}
save_result_v5b2(f'hard10_loop_v5b2_4k_n{args.n}_summary.json', summary)
print('GATE_SUMMARY', json.dumps(summary, ensure_ascii=False), flush=True)
print('DONE_V5B2_REPRO', flush=True)
