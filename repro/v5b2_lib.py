import os, json, math, random, time, re, gc, glob
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint
from transformers import get_linear_schedule_with_warmup

# =====================================================================
# v5b2 = v5b mechanism (per-step node readout CE), trained properly.
# ONE mechanism per cycle. No InfoNCE, no positive/renamed forward.
# Changes vs v5b are EXECUTION only:
#   - 400 steps (1 epoch instead of 10% epoch)
#   - checkpoint every 100 steps + pick best by node_acc (not by loss)
#   - teacher-forced early-decode loss sweep (cheap shortcut diagnostic)
# =====================================================================
HARD_HOP = int(globals().get('HARD_HOP', 10))
PROSQA_MAX_PREFIX = int(globals().get('PROSQA_MAX_PREFIX', 1400))
PROSQA_MAX_SUFFIX = int(globals().get('PROSQA_MAX_SUFFIX', 256))
CATS = list(globals().get('CATS', []))
PEOPLE = list(globals().get('PEOPLE', []))
EXP = 'hard10_loop_v5b2_4k'
TAG = 'k10'
K = int(HARD_HOP)
NODE_W = 0.5
MAX_NEW = 32
MAX_STEPS = 400
SAVE_EVERY = 100
DIRECT_BASELINE = 0.525
GATE_MIN_FULL = DIRECT_BASELINE + 0.03
GATE_MIN_GAP = 0.05
GATE_MIN_NODEACC = 0.10

try:
    CKPT_SRC_DIR = os.path.dirname(CKPT)          # v5a warm start, downloaded by setup
except NameError:
    CKPT_SRC_DIR = os.path.join(globals().get('CKPT_DIR', os.path.join(globals().get('WORK','.'),'checkpoints')), 'hard10_loop_v5a_4k_k10')
V5B2_ROOT = os.path.join(globals().get('WORK','.'), 'v5b2')
CKPT_OUT_DIR = os.path.join(V5B2_ROOT, 'checkpoints', EXP, TAG)
RESULT_OUT_DIR = os.path.join(V5B2_ROOT, 'results', EXP)
LOG_OUT_DIR = os.path.join(V5B2_ROOT, 'logs', EXP)
for d in (CKPT_SRC_DIR, CKPT_OUT_DIR, RESULT_OUT_DIR, LOG_OUT_DIR):
    os.makedirs(d, exist_ok=True)
print('warm ckpt files:', os.listdir(CKPT_SRC_DIR)[:10], flush=True)

SYMBOLS = list(PEOPLE) + list(CATS)
if not SYMBOLS:
    # Derive from hard data (PEOPLE/CATS are not exported as globals in this notebook)
    _seen = set()
    for _src_name in ('HARD_TRAIN_4K', 'HARD_TRAIN_2K', 'HARD_VALID', 'HARD_TEST'):
        for _ex in globals().get(_src_name, []) or []:
            for _st in _ex.get('steps', []):
                for _m in re.findall(r'\ban?\s+([A-Za-z]+)', str(_st)):
                    _seen.add(_m.lower())
    SYMBOLS = sorted(_seen)
SYM2ID = {s: i for i, s in enumerate(SYMBOLS)}
N_SYM = len(SYMBOLS)
if N_SYM == 0:
    raise RuntimeError('Could not derive symbol vocabulary (N_SYM==0). Check CATS/PEOPLE or hard data steps.')
print('symbols:', N_SYM, 'sample:', SYMBOLS[:8], flush=True)


def nodes_from_steps(steps, k=K):
    out = []
    for s in list(steps)[:k]:
        m = re.findall(r'\ban?\s+([A-Za-z]+)', str(s))
        v = m[-1].lower() if m else None
        out.append(int(SYM2ID[v]) if v in SYM2ID else 0)
    while len(out) < k:
        out.append(out[-1] if out else 0)
    return out[:k]


class HardLoopDatasetV5B(Dataset):
    def __init__(self, examples, k=K, max_len=PROSQA_MAX_PREFIX):
        self.items = []
        self.k = int(k)
        self.skipped = 0
        for ex in examples:
            if len(ex['steps']) < self.k:
                self.skipped += 1
                continue
            prefix = prosqa_prompt(ex['question'])
            ans = ex['answer']
            suffix = ' ' + (ans if str(ans).lower().startswith('the answer') else f'The answer is {ans}')
            p_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
            s_ids = tokenizer(suffix, add_special_tokens=False)['input_ids']
            if len(p_ids) > max_len:
                p_ids = p_ids[-max_len:]
            if len(s_ids) > PROSQA_MAX_SUFFIX or len(s_ids) < 2:
                self.skipped += 1
                continue
            self.items.append({
                'prefix_ids': torch.tensor(p_ids, dtype=torch.long),
                'suffix_ids': torch.tensor(s_ids, dtype=torch.long),
                'node_ids': torch.tensor(nodes_from_steps(ex['steps'], self.k), dtype=torch.long),
            })
        print(f'HardLoopDatasetV5B k={self.k}: {len(self.items)} | skipped={self.skipped}', flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class LoopedLatentEngineV5B(nn.Module):
    def __init__(self, base_model, loop_start=8, loop_end=15, n_symbols=N_SYM):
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
            if 'rotary' in name.lower() or 'rope' in name.lower():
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

    def _forward_hidden(self, input_ids, k, collect_traj=False, ablate='none', traj_pos=None):
        h = self.emb(input_ids)
        b, s, _ = h.shape
        dev = h.device
        tp = int(traj_pos) if traj_pos is not None else s - 1
        pos_ids = torch.arange(s, dtype=torch.long, device=dev).unsqueeze(0).expand(b, -1)
        pos = self._get_pos(h, pos_ids)
        h = self._run_layers(h, self.layers[:self.loop_start], position_embeddings=pos, position_ids=pos_ids)
        traj = []
        if ablate == 'zero':
            h = torch.zeros_like(h)
            for _ in range(int(k)):
                traj.append(h[:, tp, :])
            traj_t = torch.stack(traj, dim=1) if (collect_traj and traj) else None
            if self.loop_end + 1 < len(self.layers):
                h = self._run_layers(h, self.layers[self.loop_end + 1:], position_embeddings=pos, position_ids=pos_ids)
            return self.norm(h), traj_t
        if ablate == 'noloop':
            h = self._run_layers(h, self.layers[self.loop_start:self.loop_end + 1],
                                 position_embeddings=pos, position_ids=pos_ids)
            traj.append(h[:, tp, :])
            traj_t = torch.stack(traj, dim=1) if (collect_traj and traj) else None
            if self.loop_end + 1 < len(self.layers):
                h = self._run_layers(h, self.layers[self.loop_end + 1:], position_embeddings=pos, position_ids=pos_ids)
            return self.norm(h), traj_t
        first_h = None
        for step_i in range(int(k)):
            def _loop_fn(h_in, pos=pos, pos_ids=pos_ids):
                return self._run_layers(h_in, self.layers[self.loop_start:self.loop_end + 1],
                                        position_embeddings=pos, position_ids=pos_ids)
            if torch.is_grad_enabled():
                h = checkpoint(_loop_fn, h, use_reentrant=False)
            else:
                h = _loop_fn(h)
            if step_i == 0:
                first_h = h
            traj.append(h[:, tp, :])
        if ablate == 'shuffle' and first_h is not None:
            h = first_h
        traj_t = torch.stack(traj, dim=1) if (collect_traj and traj) else None
        if self.loop_end + 1 < len(self.layers):
            h = self._run_layers(h, self.layers[self.loop_end + 1:], position_embeddings=pos, position_ids=pos_ids)
        return self.norm(h), traj_t

    def forward(self, prefix_ids, suffix_ids, k, collect_traj=False, ablate='none'):
        input_ids = torch.cat([prefix_ids, suffix_ids], dim=1)
        h, traj = self._forward_hidden(input_ids, k, collect_traj=collect_traj, ablate=ablate,
                                       traj_pos=prefix_ids.shape[1] - 1)
        logits = self.lm_head(h)
        labels = torch.full((input_ids.shape[0], input_ids.shape[1]), -100, dtype=torch.long, device=input_ids.device)
        labels[:, prefix_ids.shape[1]:] = suffix_ids
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        return loss, traj

    @torch.no_grad()
    def generate(self, prefix_ids, k, max_new=MAX_NEW, ablate='none'):
        self.model.eval()
        ids = prefix_ids.clone()
        for _ in range(int(max_new)):
            h, _ = self._forward_hidden(ids, k, collect_traj=False, ablate=ablate)
            nxt = self.lm_head(h)[:, -1, :].argmax(-1, keepdim=True)
            tok = int(nxt.item())
            if tok == tokenizer.eos_token_id:
                break
            ids = torch.cat([ids, nxt], dim=1)
        gen = ids[0, prefix_ids.shape[1]:].tolist()
        return tokenizer.decode(gen, skip_special_tokens=True)


def save_v5b2_ckpt(engine, step, best, tag=None):
    tag = tag or f'step{int(step):04d}'
    meta = {'engine': engine.state_dict(), 'step': int(step), 'best': float(best),
            'cfg': {'kind': 'looped_latent_v5b2', 'k': int(K), 'n_symbols': N_SYM,
                    'loop_start': engine.loop_start, 'loop_end': engine.loop_end}}
    p_tag = os.path.join(CKPT_OUT_DIR, tag + '.pt')
    p_latest = os.path.join(CKPT_OUT_DIR, 'latest.pt')
    torch.save(meta, p_tag)
    torch.save(meta, p_latest)
    return p_tag


def load_v5b2_ckpt(engine, path):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    sd = ck['engine']
    target = engine.state_dict()
    loadable = {n: v for n, v in sd.items() if n in target and target[n].shape == v.shape}
    missing, unexpected = engine.load_state_dict(loadable, strict=False)
    print(f'loaded {os.path.basename(path)} step={ck.get("step")} '
          f'loaded={len(loadable)}/{len(target)} missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    engine.to(DEVICE)
    return ck


def unfreeze_loop(engine):
    # CRITICAL FIX: cell 4 freezes the whole base model. In v5/v5b only the
    # auxiliary head was trainable, so the recurrent block itself NEVER changed
    # (that is why v5a full == direct 0.525). Unfreeze only the looped block.
    n_tensors = 0
    for p in engine.model.model.layers[engine.loop_start:engine.loop_end + 1].parameters():
        p.requires_grad_(True)
        n_tensors += 1
    try:
        engine.model.enable_input_require_grads()
    except Exception:
        pass
    engine.model.config.use_cache = False
    engine.model.gradient_checkpointing_enable()
    trainable = sum(p.numel() for p in engine.parameters() if p.requires_grad)
    print(f'unfroze loop layers {engine.loop_start}..{engine.loop_end}: '
          f'{n_tensors} tensors | trainable={trainable/1e6:.1f}M params', flush=True)
    return trainable


def train_v5b2(engine, samples, k=K, max_steps=MAX_STEPS, lr=1e-5, grad_accum=4, save_every=SAVE_EVERY):
    ck = torch.load(os.path.join(CKPT_SRC_DIR, 'latest.pt'), map_location='cpu', weights_only=False)
    sd = ck['engine']
    target = engine.state_dict()
    loadable = {n: v for n, v in sd.items() if n in target and target[n].shape == v.shape}
    missing, unexpected = engine.load_state_dict(loadable, strict=False)
    print(f'warm start step={ck.get("step")} loaded={len(loadable)}/{len(target)} '
          f'missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    ds = HardLoopDatasetV5B(samples, k=int(k))
    if len(ds) < 4:
        raise RuntimeError('dataset too small')
    loader = DataLoader(ds, batch_size=1, shuffle=True, drop_last=True, num_workers=0, collate_fn=lambda b: b[0])
    steps = min(max(1, int(math.ceil(len(ds) / grad_accum))), int(max_steps))
    params = [p for p in engine.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, max(1, int(0.05 * steps)), steps)
    engine.train()
    step = 0; micro = 0; t0 = time.time()
    ans_hist = []; node_hist = []; loss_hist = []
    it = iter(loader)
    while step < steps:
        try:
            item = next(it)
        except StopIteration:
            it = iter(loader)
            item = next(it)
        prefix = item['prefix_ids'].unsqueeze(0).to(DEVICE)
        suffix = item['suffix_ids'].unsqueeze(0).to(DEVICE)
        node_ids = item['node_ids'].unsqueeze(0).to(DEVICE)
        ans_loss, traj = engine(prefix, suffix, int(k), collect_traj=True, ablate='none')
        node_logits = engine.node_head(engine.norm(traj))
        node_ce = F.cross_entropy(node_logits.view(-1, N_SYM), node_ids.view(-1))
        total = ans_loss + NODE_W * node_ce
        (total / grad_accum).backward()
        ans_hist.append(float(ans_loss.item()))
        node_hist.append(float(node_ce.item()))
        loss_hist.append(float(total.item()))
        micro += 1
        if micro == grad_accum:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(); micro = 0; step += 1
            if step % 10 == 0 or step == steps:
                rec = {'exp': EXP, 'tag': TAG, 'step': step, 'k': int(k),
                       'ans_loss': round(sum(ans_hist[-50:]) / len(ans_hist[-50:]), 5),
                       'node_ce': round(sum(node_hist[-50:]) / len(node_hist[-50:]), 5),
                       'loss': round(sum(loss_hist[-50:]) / len(loss_hist[-50:]), 5),
                       'lr': sched.get_last_lr()[0], 'elapsed_s': round(time.time() - t0, 1)}
                print(rec, flush=True)
                with open(os.path.join(LOG_OUT_DIR, TAG + '.jsonl'), 'a') as f:
                    f.write(json.dumps(rec) + '\n')
            if step % save_every == 0 or step == steps:
                p = save_v5b2_ckpt(engine, step, min(loss_hist[-50:]))
                print(f'CHECKPOINT_SAVED step={step} path={p}', flush=True)
    print(f'[{EXP}/{TAG}] train done step={step} time={time.time()-t0:.0f}s', flush=True)
    return engine


@torch.no_grad()
def node_acc_v5b2(engine, examples, k=K, n=100):
    ok = 0; tot = 0
    engine.model.eval()
    for ex in examples[:int(n)]:
        ids = tokenizer(prosqa_prompt(ex['question']), add_special_tokens=False)['input_ids'][-PROSQA_MAX_PREFIX:]
        ids_t = torch.tensor([ids], device=DEVICE)
        _, traj = engine._forward_hidden(ids_t, int(k), collect_traj=True, ablate='none')
        pred = engine.node_head(engine.norm(traj)).argmax(-1)[0].tolist()
        gold = nodes_from_steps(ex['steps'], int(k))
        ok += sum(int(a == b) for a, b in zip(pred, gold))
        tot += int(k)
    return {'node_acc': round(ok / max(1, tot), 5), 'n_examples': int(n), 'n_steps': tot}


@torch.no_grad()
def early_decode_loss_sweep(engine, examples, ks=(0, 2, 4, 6, 8, 10), n=100):
    # Teacher-forced NLL of the gold answer after k loop passes.
    # If loss at k=0 is already close to loss at k=10, the loop is inert/shortcut.
    engine.model.eval()
    out = {}
    for kk in ks:
        losses = []
        for ex in examples[:int(n)]:
            prefix = prosqa_prompt(ex['question'])
            ans = ex['answer']
            suffix = ' ' + (ans if str(ans).lower().startswith('the answer') else f'The answer is {ans}')
            p_ids = tokenizer(prefix, add_special_tokens=False)['input_ids'][-PROSQA_MAX_PREFIX:]
            s_ids = tokenizer(suffix, add_special_tokens=False)['input_ids']
            if len(s_ids) < 2:
                continue
            p = torch.tensor([p_ids], dtype=torch.long, device=DEVICE)
            s = torch.tensor([s_ids], dtype=torch.long, device=DEVICE)
            loss, _ = engine(p, s, int(kk), collect_traj=False, ablate='none')
            losses.append(float(loss.item()))
        out[str(int(kk))] = round(sum(losses) / max(1, len(losses)), 5)
        print(f'EARLY_DECODE k={kk} ans_nll={out[str(int(kk))]}', flush=True)
    return {'loss_by_k': out, 'n_examples': int(n), 'interp': 'lower=answer already readable; flat over k=loop inert'}


@torch.no_grad()
def eval_v5b2(engine, examples, k=K, n=100, max_new=MAX_NEW, order='both', ablate='none', label=''):
    n = min(int(n), len(examples))
    variants = []
    for ex in examples[:n]:
        if order in ('both', 'orig'):
            variants.append((ex, ex['question'], 'orig'))
        if order in ('both', 'swap'):
            variants.append((ex, swap_prosqa_question(ex), 'swap'))
    rows = []; correct = 0; tok_sum = 0; trunc = 0; t0 = time.time()
    for i, (ex, q, which) in enumerate(variants):
        ids = tokenizer(prosqa_prompt(q), add_special_tokens=False)['input_ids'][-PROSQA_MAX_PREFIX:]
        ids_t = torch.tensor([ids], device=DEVICE)
        text = engine.generate(ids_t, int(k), max_new=max_new, ablate=ablate)
        ntok = len(tokenizer(text, add_special_tokens=False)['input_ids'])
        if ntok >= max_new:
            trunc += 1
        ok = _norm_answer(text) == _target_key(ex)
        correct += int(ok); tok_sum += ntok
        rows.append({'i': i, 'which': which, 'target': ex['answer'], 'pred': _norm_answer(text), 'ok': ok, 'out': text})
        if (i + 1) % 50 == 0:
            print(f'{label} {i+1}/{len(variants)} acc={correct/(i+1):.3f} tok={tok_sum/(i+1):.1f}', flush=True)
    def acc_for(w):
        d = [x for x in rows if x['which'] == w]
        return (sum(x['ok'] for x in d) / len(d)) if d else None
    res = {'acc': round(correct / max(1, len(rows)), 5), 'acc_orig': acc_for('orig'), 'acc_swap': acc_for('swap'),
           'n': len(rows), 'n_examples': n, 'avg_tokens': round(tok_sum / max(1, len(rows)), 2),
           'truncated': trunc, 'mode': 'looped_v5b2', 'k': int(k), 'ablate': ablate,
           'sec': round(time.time() - t0, 1), 'details': rows}
    return res


def save_result_v5b2(name, obj):
    path = os.path.join(RESULT_OUT_DIR, name)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    print('saved', path, flush=True)
    return path

print('V5B2_LIB_READY exp=', EXP, 'steps=', MAX_STEPS, 'node_w=', NODE_W, flush=True)
