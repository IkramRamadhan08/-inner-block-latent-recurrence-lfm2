# 9. ProsQA latent-reasoning pilot (source of truth prototype)
# This cell assumes the setup cells (model/tokenizer/engine) have already run.
import os, re, json, math, random, time, gc, urllib.request
from collections import Counter
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

PROSQA_DIR = globals().get('PROSQA_DIR', os.path.join(globals().get('WORK','.'), 'prosqa_data'))
os.makedirs(PROSQA_DIR, exist_ok=True)
PROSQA_URLS = {
    'train': 'https://raw.githubusercontent.com/tml-epfl/coconut/main/data/prosqa_train.json',
    'valid': 'https://raw.githubusercontent.com/tml-epfl/coconut/main/data/prosqa_valid.json',
    'test':  'https://raw.githubusercontent.com/tml-epfl/coconut/main/data/prosqa_test.json',
}
PROSQA_FILES = {k: os.path.join(PROSQA_DIR, f'prosqa_{k}.json') for k in PROSQA_URLS}


def _load_prosqa_split(name):
    p = PROSQA_FILES[name]
    if not os.path.exists(p):
        print('download', name, '...', flush=True)
        urllib.request.urlretrieve(PROSQA_URLS[name], p)
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def _prep_prosqa(ex):
    q = (ex.get('question') or '').strip()
    steps = [str(s).strip() for s in (ex.get('steps') or []) if str(s).strip()]
    ans = (ex.get('answer') or '').strip()
    if not q or not steps or not ans:
        return None
    out = {'question': q, 'steps': steps, 'answer': ans}
    for k in ('idx_to_symbol', 'edges', 'root', 'target', 'neg_target'):
        if k in ex:
            out[k] = ex[k]
    return out


prosqa_train_all = [e for e in (_prep_prosqa(x) for x in _load_prosqa_split('train')) if e]
prosqa_valid_all = [e for e in (_prep_prosqa(x) for x in _load_prosqa_split('valid')) if e]
prosqa_test_all  = [e for e in (_prep_prosqa(x) for x in _load_prosqa_split('test')) if e]
print('ProsQA:', len(prosqa_train_all), 'train |', len(prosqa_valid_all), 'valid |', len(prosqa_test_all), 'test')
print('test step dist:', dict(sorted(Counter(len(e['steps']) for e in prosqa_test_all).items())))
print('test hard(>=5):', sum(1 for e in prosqa_test_all if len(e['steps']) >= 5))

# Deterministic pilot subsets; official test stays untouched.
random.seed(0)
prosqa_train_pool = prosqa_train_all[:]
random.shuffle(prosqa_train_pool)
prosqa_train_2k = prosqa_train_pool[:2000]
prosqa_train_5k = prosqa_train_pool[:5000]
prosqa_valid = prosqa_valid_all[:300]
prosqa_test = prosqa_test_all[:]
prosqa_test_hard = [e for e in prosqa_test if len(e['steps']) >= 5]

# ---- Special tokens -------------------------------------------------------
# <bot>/<eot> mark the latent segment. <pause> is a fixed-token control.
if '_PROSQA_INIT' not in globals():
    # The kernel may still contain weights from the interrupted rescue run.
    # Restore the pristine base model BEFORE resizing the embedding table.
    try:
        reset_model()
        print('reset_model: pristine base restored')
    except Exception as e:
        print('reset_model skipped:', repr(e))
    _needed = ['<bot>', '<eot>', '<pause>']
    _missing = [t for t in _needed if t not in tokenizer.get_vocab()]
    _old_vocab = len(tokenizer)
    if _missing:
        tokenizer.add_special_tokens({'additional_special_tokens': _missing})
        model.resize_token_embeddings(len(tokenizer))
        with torch.no_grad():
            emb = model.get_input_embeddings()
            out = model.get_output_embeddings()
            for t in _missing:
                tid = tokenizer.convert_tokens_to_ids(t)
                if tid >= _old_vocab:
                    emb.weight[tid].copy_(emb.weight[:_old_vocab].mean(0))
                    if out is not None and out.weight.shape[0] == len(tokenizer):
                        out.weight[tid].copy_(out.weight[:_old_vocab].mean(0))
    # Cache the resized pristine model for resets.
    BASE_STATE_PROSQA = {k: v.detach().to('cpu').clone() for k, v in model.state_dict().items()}
    _PROSQA_INIT = True
    print('ProsQA init: vocab', len(tokenizer), '| added', _missing)
else:
    print('ProsQA init already present; reuse special tokens and BASE_STATE_PROSQA')
BOT_ID = tokenizer.convert_tokens_to_ids('<bot>')
EOT_ID = tokenizer.convert_tokens_to_ids('<eot>')
PAUSE_ID = tokenizer.convert_tokens_to_ids('<pause>')
print('special ids:', BOT_ID, EOT_ID, PAUSE_ID)


def reset_model_prosqa():
    model.load_state_dict(BASE_STATE_PROSQA)
    model.config.use_cache = False


# ---- Prompt / dataset ------------------------------------------------------
PROSQA_MAX_PREFIX = 1024
PROSQA_MAX_SUFFIX = 512


def prosqa_prompt(q):
    if getattr(tokenizer, 'chat_template', None):
        return tokenizer.apply_chat_template(
            [{'role': 'user', 'content': q}],
            tokenize=False, add_generation_prompt=True)
    return 'Question: ' + q + '\nAnswer:'


def swap_prosqa_question(ex):
    """Swap the two candidates in the final 'Is A a X or Y?' sentence.
    The graph and the correct target are unchanged; a position-biased model will change its answer."""
    q = ex['question']
    m = re.search(r'Is\s+([A-Za-z]+)\s+an?\s+([a-z]+)\s+or\s+([a-z]+)\?', q, re.I)
    if not m:
        return q
    return q[:m.start()] + f'Is {m.group(1)} a {m.group(3)} or {m.group(2)}?' + q[m.end():]


def _norm_answer(s):
    s = (s or '').strip()
    m = re.findall(r'([A-Za-z]+)\s+is\s+an?\s+([a-z]+)', s, re.I)
    if m:
        return f'{m[-1][0].lower()} is a {m[-1][1].lower()}.'
    return s.lower().strip()


def _target_key(ex):
    return _norm_answer(ex['answer'])


def build_prosqa_pair(ex, k, c=1, mode='latent', randomize_order=False, all_latent=False):
    """mode='cot' -> full CoT; mode='nocot' -> answer only; mode='latent' -> k continuous thoughts.
    all_latent=True removes *all* language steps for every example, including examples
    whose step count is greater than k. This is the only safe final-stage setting."""
    q = swap_prosqa_question(ex) if randomize_order and random.random() < 0.5 else ex['question']
    prompt = prosqa_prompt(q)
    steps = ex['steps']
    ans = ex['answer']
    if mode == 'cot':
        prefix = prompt
        suffix = '\n'.join(steps + [ans]) + tokenizer.eos_token
    elif mode == 'nocot':
        prefix = prompt
        suffix = ans + tokenizer.eos_token
    elif mode == 'pause':
        prefix = prompt + '<bot>' + ('<pause>' * int(k))
        suffix = '<eot>' + ans + tokenizer.eos_token
    else:
        if int(k) <= 0:
            prefix = prompt
            suffix = ans + tokenizer.eos_token
        else:
            if all_latent:
                rem = []
            else:
                s = min(int(k) // int(c), len(steps))
                rem = steps[s:]
            prefix = prompt + '<bot>'
            suffix = '<eot>' + ('\n'.join(rem + [ans]) if rem else ans) + tokenizer.eos_token
    return prefix, suffix


class ProsQADataset(Dataset):
    def __init__(self, examples, k, c=1, mode='latent', max_prefix=PROSQA_MAX_PREFIX,
                 max_suffix=PROSQA_MAX_SUFFIX, randomize_order=False, all_latent=False):
        self.items = []
        self.k = int(k)
        self.mode = mode
        self.all_latent = bool(all_latent)
        self.trunc = 0
        self.too_long = 0
        for ex in examples:
            prefix, suffix = build_prosqa_pair(ex, k, c=c, mode=mode, randomize_order=randomize_order,
                                               all_latent=self.all_latent)
            p_ids = tokenizer(prefix, add_special_tokens=False)['input_ids']
            s_ids = tokenizer(suffix, add_special_tokens=False)['input_ids']
            if len(p_ids) > max_prefix:
                p_ids = p_ids[-max_prefix:]
                self.trunc += 1
            if len(s_ids) > max_suffix:
                self.too_long += 1
                continue
            if len(s_ids) < 2:
                continue
            self.items.append({
                'prefix_ids': torch.tensor(p_ids, dtype=torch.long),
                'suffix_ids': torch.tensor(s_ids, dtype=torch.long),
                'k': self.k,
            })
        print(f'ProsQADataset mode={mode} k={k}: {len(self.items)} | prefix_trunc={self.trunc} | suffix_too_long={self.too_long}')

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


# ---- Latent generation with forced <eot> ----------------------------------
@torch.no_grad()
def generate_prosqa_latent(eng, prefix_ids, k, max_new=32, ablate='none', mean_z=None, eot_id=EOT_ID):
    eng.model.eval()
    dev = prefix_ids.device
    cur = eng.emb(prefix_ids)
    mask = torch.ones(cur.shape[:2], dtype=torch.long, device=dev)
    z_prev = None
    for t in range(int(k)):
        z = eng._step(cur, mask, z_prev, ablate=ablate)
        if ablate == 'mean' and mean_z is not None:
            z = mean_z.to(z.device).expand_as(z).clone()
        cur, mask = eng._push(cur, mask, z)
        z_prev = z
    # Force the <eot> token: the answer must be generated after latent mode closes.
    eot = torch.full((cur.shape[0], 1), int(eot_id), dtype=torch.long, device=dev)
    cur = torch.cat([cur, eng.emb(eot)], dim=1)
    mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=dev)], dim=1)
    out_ids = []
    for _ in range(int(max_new)):
        out = eng.model(inputs_embeds=cur, attention_mask=mask, use_cache=False)
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        if int(nxt.item()) == tokenizer.eos_token_id:
            break
        out_ids.append(int(nxt.item()))
        cur = torch.cat([cur, eng.emb(nxt)], dim=1)
        mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=dev)], dim=1)
    return tokenizer.decode(out_ids, skip_special_tokens=True)


@torch.no_grad()
def generate_prosqa_latent_cached(eng, prefix_ids, k, max_new=32, ablate='none',
                                  mean_z=None, eot_id=EOT_ID):
    """KV-cached version of generate_prosqa_latent.

    The prefix is processed once; each latent thought and each generated token only
    runs the model on one new embedding. This is the fair low-latency path for the
    final latent agent. The uncached function above is kept for equivalence checks.
    """
    eng.model.eval()
    eng.model.config.use_cache = True
    dev = prefix_ids.device
    cur = eng.emb(prefix_ids)
    mask = torch.ones(cur.shape[:2], dtype=torch.long, device=dev)
    out = eng.model(inputs_embeds=cur, attention_mask=mask, use_cache=True,
                    output_hidden_states=True)
    past = out.past_key_values
    h = eng.readout(out.hidden_states)
    z_prev = None
    for _ in range(int(k)):
        if ablate == 'zero':
            z = torch.zeros_like(h)
        elif ablate == 'mean' and mean_z is not None:
            z = mean_z.to(h.device).expand_as(h).clone()
        else:
            z = eng.injector(h, z_prev)
        z_emb = eng.proj(z) if eng.proj is not None else z
        mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=dev)], dim=1)
        out = eng.model(inputs_embeds=z_emb.unsqueeze(1), attention_mask=mask,
                        past_key_values=past, use_cache=True, output_hidden_states=True)
        past = out.past_key_values
        h = eng.readout(out.hidden_states)
        z_prev = z
    eot = torch.full((mask.shape[0], 1), int(eot_id), dtype=torch.long, device=dev)
    mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=dev)], dim=1)
    out = eng.model(inputs_embeds=eng.emb(eot), attention_mask=mask,
                    past_key_values=past, use_cache=True)
    past = out.past_key_values
    out_ids = []
    for _ in range(int(max_new)):
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        if int(nxt.item()) == tokenizer.eos_token_id:
            break
        out_ids.append(int(nxt.item()))
        mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=dev)], dim=1)
        out = eng.model(inputs_embeds=eng.emb(nxt), attention_mask=mask,
                        past_key_values=past, use_cache=True)
        past = out.past_key_values
    eng.model.config.use_cache = False
    return tokenizer.decode(out_ids, skip_special_tokens=True)


@torch.no_grad()
def generate_prosqa_text(eng, prefix_ids, max_new=256):
    eng.model.eval()
    eng.model.config.use_cache = True
    out = eng.model.generate(
        input_ids=prefix_ids,
        attention_mask=torch.ones_like(prefix_ids),
        max_new_tokens=int(max_new),
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen = out[0, prefix_ids.shape[1]:]
    eng.model.config.use_cache = False
    return tokenizer.decode(gen, skip_special_tokens=True)


def eval_prosqa(eng, examples, k=0, mode='latent', n=None, max_new=32,
                ablate='none', order='both', label='', mean_z=None, cached=False):
    n = len(examples) if n is None else min(int(n), len(examples))
    variants = []
    for ex in examples[:n]:
        if order in ('both', 'orig'):
            variants.append((ex, ex['question'], 'orig'))
        if order in ('both', 'swap'):
            variants.append((ex, swap_prosqa_question(ex), 'swap'))
    rows = []
    correct = 0
    tok_sum = 0
    trunc = 0
    t0 = time.time()
    for i, (ex, q, which) in enumerate(variants):
        prompt = prosqa_prompt(q)
        ids = tokenizer(prompt, add_special_tokens=False)['input_ids'][-PROSQA_MAX_PREFIX:]
        ids_t = torch.tensor([ids], device=DEVICE)
        if mode == 'latent':
            if cached:
                text = generate_prosqa_latent_cached(eng, ids_t, k, max_new=max_new,
                                                     ablate=ablate, mean_z=mean_z)
            else:
                text = generate_prosqa_latent(eng, ids_t, k, max_new=max_new,
                                              ablate=ablate, mean_z=mean_z)
        else:
            text = generate_prosqa_text(eng, ids_t, max_new=max_new)
        pred = _norm_answer(text)
        ok = (pred == _target_key(ex))
        correct += int(ok)
        tok_sum += len(tokenizer(text, add_special_tokens=False)['input_ids'])
        trunc += int(text is None)
        rows.append({'idx': i, 'q': q, 'which': which, 'target': ex['answer'],
                     'pred': pred, 'ok': ok, 'out': text, 'steps': len(ex['steps'])})
        if (i + 1) % 50 == 0:
            print(f'{label} {i+1}/{len(variants)} acc={correct/(i+1):.3f} avg_tok={tok_sum/(i+1):.1f}', flush=True)
    def acc_for(which):
        d = [x for x in rows if x['which'] == which]
        return sum(x['ok'] for x in d) / len(d) if d else None
    return {
        'acc': correct / max(1, len(rows)),
        'acc_orig': acc_for('orig'),
        'acc_swap': acc_for('swap'),
        'n': len(rows), 'n_examples': n,
        'avg_tokens': round(tok_sum / max(1, len(rows)), 2),
        'trunc': trunc,
        'mode': mode, 'k': int(k), 'ablate': ablate,
        'sec': round(time.time() - t0, 1),
        'details': rows,
    }


def prosqa_candidate_strings(q):
    """Return the two answer strings embedded in the final ProsQA question."""
    m = re.search(r'Is\s+([A-Za-z]+)\s+an?\s+([a-z]+)\s+or\s+([a-z]+)\?', q, re.I)
    if not m:
        return []
    name, a, b = m.group(1), m.group(2), m.group(3)
    return [f'{name} is a {a}.', f'{name} is a {b}.']


@torch.no_grad()
def score_prosqa_candidates(eng, prefix_ids, k, q, include_eos=True):
    """Latent reasoning followed by candidate scoring; generates zero answer tokens."""
    eng.model.eval()
    dev = prefix_ids.device
    cur = eng.emb(prefix_ids)
    mask = torch.ones(cur.shape[:2], dtype=torch.long, device=dev)
    z_prev = None
    for _ in range(int(k)):
        z = eng._step(cur, mask, z_prev)
        cur, mask = eng._push(cur, mask, z)
        z_prev = z
    eot = torch.full((cur.shape[0], 1), int(EOT_ID), dtype=torch.long, device=dev)
    cur = torch.cat([cur, eng.emb(eot)], dim=1)
    mask = torch.cat([mask, torch.ones((mask.shape[0], 1), dtype=mask.dtype, device=dev)], dim=1)
    cur_len = cur.shape[1]
    cands = prosqa_candidate_strings(q)
    scores = []
    for cand in cands:
        ids = tokenizer(cand, add_special_tokens=False)['input_ids']
        if include_eos:
            ids = ids + [tokenizer.eos_token_id]
        ids_t = torch.tensor([ids], dtype=torch.long, device=dev)
        seq = torch.cat([cur, eng.emb(ids_t)], dim=1)
        am = torch.ones(seq.shape[:2], dtype=torch.long, device=dev)
        out = eng.model(inputs_embeds=seq, attention_mask=am, use_cache=False)
        logits = out.logits[0, cur_len - 1:cur_len - 1 + len(ids)]
        lp = F.log_softmax(logits, dim=-1).gather(-1, ids_t[0].unsqueeze(-1)).sum().item()
        scores.append(lp)
    return cands, scores


def eval_prosqa_candidates(eng, examples, k=6, n=None, order='both', label='', include_eos=True):
    """Evaluate the latent model as a two-way answer selector (no generated tokens)."""
    n = len(examples) if n is None else min(int(n), len(examples))
    variants = []
    for ex in examples[:n]:
        if order in ('both', 'orig'):
            variants.append((ex, ex['question'], 'orig'))
        if order in ('both', 'swap'):
            variants.append((ex, swap_prosqa_question(ex), 'swap'))
    rows = []
    correct = 0
    t0 = time.time()
    for i, (ex, q, which) in enumerate(variants):
        prompt = prosqa_prompt(q)
        ids = tokenizer(prompt, add_special_tokens=False)['input_ids'][-PROSQA_MAX_PREFIX:]
        ids_t = torch.tensor([ids], device=DEVICE)
        cands, scores = score_prosqa_candidates(eng, ids_t, k, q, include_eos=include_eos)
        if cands:
            pred = _norm_answer(cands[int(max(range(len(scores)), key=lambda j: scores[j]))])
        else:
            pred = ''
        ok = (pred == _target_key(ex))
        correct += int(ok)
        rows.append({'idx': i, 'q': q, 'which': which, 'target': ex['answer'],
                     'pred': pred, 'ok': ok, 'scores': scores, 'cands': cands,
                     'steps': len(ex['steps'])})
        if (i + 1) % 50 == 0:
            print(f'{label} {i+1}/{len(variants)} acc={correct/(i+1):.3f}', flush=True)
    def acc_for(which):
        d = [x for x in rows if x['which'] == which]
        return sum(x['ok'] for x in d) / len(d) if d else None
    return {
        'acc': correct / max(1, len(rows)),
        'acc_orig': acc_for('orig'),
        'acc_swap': acc_for('swap'),
        'n': len(rows), 'n_examples': n,
        'avg_tokens': 0.0,
        'trunc': 0,
        'mode': 'latent_candidates', 'k': int(k), 'ablate': 'none',
        'sec': round(time.time() - t0, 1),
        'details': rows,
    }


# ---- Training --------------------------------------------------------------
def _prosqa_lr(k):
    # Stage 0/1 can move more; later stages are refinement.
    return {0: 2e-5, 1: 2e-5, 2: 1.5e-5, 3: 1.2e-5, 4: 1e-5, 5: 8e-6, 6: 6e-6}.get(int(k), 8e-6)


def save_prosqa_ckpt(exp, tag, engine, step, best, mode='latent'):
    d = stage_dir(exp, tag)
    path = os.path.join(d, 'latest.pt')
    torch.save({
        'engine': engine.state_dict(),
        'step': int(step),
        'best': float(best),
        'cfg': {'readout': engine.readout.mode, 'inject': engine.injector.mode,
                'suffix': 'prosqa', 'c_thought': 1, 'mode': mode,
                'format': FORMAT, 'bot_id': BOT_ID, 'eot_id': EOT_ID},
    }, path)
    return path


def train_prosqa_stage(exp, tag, engine, k, epochs=1, samples=None, mode='latent',
                       c=1, grad_accum=8, max_steps=None, lr=None, randomize_order=True,
                       all_latent=False):
    samples = prosqa_train_2k if samples is None else samples
    ds = ProsQADataset(samples, k, c=c, mode=mode, randomize_order=randomize_order,
                       all_latent=all_latent)
    if len(ds) < 4:
        raise RuntimeError(f'{exp}/{tag}: dataset too small ({len(ds)})')
    loader = DataLoader(ds, batch_size=1, shuffle=True, drop_last=True, num_workers=0)
    steps = max(1, int(math.ceil(epochs * len(ds) / grad_accum)))
    if max_steps is not None:
        steps = min(steps, int(max_steps))
    lr = _prosqa_lr(k) if lr is None else lr
    params = [p for p in engine.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, num_warmup_steps=max(1, int(0.05 * steps)),
                                            num_training_steps=steps)
    engine.train()
    step = 0
    micro = 0
    losses = []
    t0 = time.time()
    it = iter(loader)
    while step < steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        prefix = batch['prefix_ids'].to(DEVICE)
        suffix = batch['suffix_ids'].to(DEVICE)
        out = engine(prefix, int(k), suffix)
        loss = out.loss
        (loss / grad_accum).backward()
        losses.append(float(loss.item()))
        micro += 1
        if micro == grad_accum:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            micro = 0
            step += 1
            if step % 10 == 0 or step == steps:
                avg = sum(losses[-50:]) / len(losses[-50:])
                rec = {'exp': exp, 'tag': tag, 'k': int(k), 'mode': mode, 'step': step,
                       'loss': round(avg, 5), 'lr': sched.get_last_lr()[0],
                       'elapsed_s': round(time.time() - t0, 1)}
                print(rec, flush=True)
                os.makedirs(os.path.join(LOG_DIR, exp), exist_ok=True)
                with open(os.path.join(LOG_DIR, exp, tag + '.jsonl'), 'a') as f:
                    f.write(json.dumps(rec) + '\n')
            if step == steps:
                save_prosqa_ckpt(exp, tag, engine, step, min(losses[-50:]) if losses else 1e9, mode=mode)
    save_prosqa_ckpt(exp, tag, engine, step, min(losses[-50:]) if losses else 1e9, mode=mode)
    print(f'[{exp}/{tag}] done step={step} time={time.time()-t0:.0f}s', flush=True)
    return engine


def run_prosqa_curriculum(exp, stages=(1, 2, 3, 4, 5, 6), readout='last', inject='replace',
                          samples=None, epochs=1, warm_start=None, max_steps_per_stage=None,
                          all_latent_final=True):
    reset_model_prosqa()
    engine = CoconutEngine(model, readout=readout, inject=inject).to(DEVICE)
    if warm_start:
        ck = torch.load(os.path.join(CKPT_BASE, warm_start, 'latest.pt'), map_location='cpu', weights_only=False)
        missing, unexpected = engine.load_state_dict(ck['engine'], strict=False)
        print('warm start', warm_start, 'step', ck.get('step'), 'missing', len(missing), 'unexpected', len(unexpected))
    prev = warm_start
    final_k = max(stages) if stages else 6
    for k in stages:
        tag = f's{k}'
        train_prosqa_stage(exp, tag, engine, k, epochs=epochs, samples=samples,
                           mode='latent', c=1, max_steps=max_steps_per_stage,
                           all_latent=bool(all_latent_final and k == final_k))
        prev = tag
    return engine


print('ProsQA definitions ready. BOT/EOT/PAUSE ids:', BOT_ID, EOT_ID, PAUSE_ID)

