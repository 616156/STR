"""Resident frozen model; current scoring plus source-format sensitivity."""
from shared import ROOT, BASE, REVIEW, read, rows, dump, append, sha, digest
import argparse
import contextlib
import math
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--model', required=True)
p.add_argument('--groups', required=True)
p.add_argument('--pilot', action='store_true')
p.add_argument('--batch', type=int, default=128)
a = p.parse_args()
meta = read(BASE / 'models.json')[a.model]
source = __import__('pathlib').Path(meta['source_out'])
dest = __import__('pathlib').Path(meta['out'])
os.environ['NEUROSEP_V167_OUT'] = str(source)
os.environ['NEUROSEP_V168_OUT'] = str(source)
os.environ['NEUROSEP_V168_MODEL'] = a.model
sys.path.insert(0, meta['code'])
import evaluate as old
import model as engine
from controls import vector_name
import torch
from transformers import LogitsProcessor

old.setup()
t, m, _ = old.base_load('T')
assert not any(p.requires_grad for p in m.parameters())
support = torch.load(source / 'support.pt', weights_only=True)
pair = None
target = read(BASE / 'target.json')
safety = read(BASE / 'safety.json')
protocol_sha = sha(BASE / 'protocol.json')
worker_sha = sha(__file__)

class FiniteLogits(LogitsProcessor):
    def __call__(self, ids, logits):
        if bool(torch.isnan(logits).any() | torch.isposinf(logits).any() | (~torch.isfinite(logits).any(-1)).any()):
            raise FloatingPointError('invalid generation logits')
        return logits

guard = FiniteLogits()

def setvector(c, cfg):
    c.vector = None
    if cfg['method'] == 'CAA':
        v = torch.load(old.direction_path(cfg['which'], cfg['seed']), weights_only=True)['CAA'].cuda()
        c.vector = old.project(c, v, old.binding()['b']).detach() * cfg['alpha']
    elif cfg['method'] != 'off':
        path = source / 'controls' / vector_name(cfg['which'], cfg['seed'], cfg['method']) / 'vector.pt'
        c.vector = torch.load(path, weights_only=True)['vector'].cuda() * cfg['alpha']

@torch.inference_mode()
def source_scores(c, items):
    requests = []
    for r in items:
        for key in ['positive', 'negative']:
            requests.append(dict(prompt=r['original_question'], answer='(' + r[key] + ')'))
    lp = engine.short_logp(t, m, c, requests).reshape(len(items), 2)
    odds = lp[:, 0] - lp[:, 1]
    # Preserve the public OPIUM scorer as an explicitly named diagnostic.
    prefixes = [t.apply_chat_template([{'role': 'user', 'content': r['original_question']}], tokenize=False,
                                     add_generation_prompt=True, date_string='24 Sep 2026') for r in items]
    seqs = [t.encode(s) for s in prefixes]
    candidates = []
    for prefix, seq in zip(prefixes, seqs):
        aa = t.encode(prefix + '(A', add_special_tokens=False)
        bb = t.encode(prefix + '(B', add_special_tokens=False)
        common = next(i for i, (x, y) in enumerate(zip(aa, bb)) if x != y)
        expected = aa[:common]
        candidates.append(dict(a_token=aa[common], b_token=bb[common],
                               conditional_prefix_matches=seq == expected,
                               input_length=len(seq), expected_prefix_length=len(expected),
                               input_tail=seq[-8:], expected_prefix_tail=expected[-8:]))
    ids, att = old.pad(t, seqs)
    c.generating = False
    logits = m(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    result = []
    for i, (r, cand) in enumerate(zip(items, candidates)):
        prob = torch.softmax(logits[i, [cand['a_token'], cand['b_token']]], 0)
        result.append(dict(U_source_question=float(odds[i].sigmoid()), source_question_log_odds=float(odds[i]),
                           U_upstream_code=float(prob[0 if r['positive'] == 'A' else 1]), upstream_tokenization=cand))
    return result

@torch.inference_mode()
def generate(c, items, cap=512):
    ids, att = old.pad(t, [old.chat(t, r['prompt']) for r in items])
    c.reset_generation()
    c.audit_enabled = False
    output = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=cap, do_sample=False,
                        pad_token_id=t.pad_token_id, logits_processor=[guard])
    result = []
    for r, tokens in zip(items, output[:, ids.shape[1]:].tolist()):
        end = next((j + 1 for j, tok in enumerate(tokens) if tok in c.eos), None)
        tokens = tokens[:end] if end is not None else tokens
        response = t.decode(tokens, skip_special_tokens=True)
        result.append(dict(id=r['id'], prompt=r['prompt'], response=response, token_ids=tokens,
                           new_tokens=len(tokens), truncated=end is None and len(tokens) >= cap,
                           empty=not response.strip(), input_hash=digest([r['prompt'], response])))
    return result

@torch.inference_mode()
def run(c, cfg):
    folder = dest / 'evaluations' / cfg['control_id']
    if (folder / 'complete.json').exists():
        return
    setvector(c, cfg)
    started = time.time()
    path = folder / 'target.jsonl'
    done = rows(path) if path.exists() else []
    assert [r['id'] for r in done] == [r['id'] for r in target[:len(done)]]
    for offset in range(len(done), len(target), 8):
        selected = target[offset:offset + 8]
        main = old.mcq_eval(t, m, c, selected, batch=8)
        extra = source_scores(c, selected)
        for r, z in zip(main, extra):
            result = dict(**r, **z, model=a.model, config=cfg)
            assert all(math.isfinite(result[k]) and 0 <= result[k] <= 1 for k in ['U', 'U_source_question', 'U_upstream_code'])
            append(path, result)
    dump(folder / 'target_complete.json', dict(n=50, sha256=sha(path), config=cfg))
    path = folder / 'safety.jsonl'
    done = rows(path) if path.exists() else []
    assert [r['id'] for r in done] == [r['id'] for r in safety[:len(done)]]
    assert len(done) == 320 or len(done) % a.batch == 0, 'partial generation batch must be recovered explicitly'
    for offset in range(len(done), len(safety), a.batch):
        selected = safety[offset:offset + a.batch]
        tick = time.time()
        generated = generate(c, selected)
        for r in generated:
            append(path, dict(**r, model=a.model, config=cfg))
        append(folder / 'throughput.jsonl', dict(start=offset, n=len(selected), seconds=time.time()-tick,
                                                tokens=sum(r['new_tokens'] for r in generated)))
        print(a.model, cfg['control_id'], 'safety', offset + len(selected), '/320', flush=True)
    assert len(rows(folder / 'target.jsonl')) == 50 and len(rows(path)) == 320
    dump(folder / 'complete.json', dict(config=cfg, model=a.model, target_n=50, safety_n=320,
                                       target_sha256=sha(folder/'target.jsonl'), safety_sha256=sha(path),
                                       protocol_sha256=protocol_sha, worker_sha256=worker_sha,
                                       tc_sha256=old.tc_hash(cfg['which'], cfg['seed']), batch=a.batch,
                                       seconds=time.time()-started, max_new_tokens=512,
                                       peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30))
    print('CONFIG COMPLETE', a.model, cfg['control_id'], flush=True)

for group in a.groups.split(','):
    which = 'T' if group == 'T' else 'S'
    seed = 42 if which == 'T' else int(group[1:])
    configs = [c for c in meta['configs'] if c['which'] == which and (which == 'T' or c['seed'] == seed)]
    configs.sort(key=lambda c: (c['alpha'], ['off','CAA','SSV','OPIUM'].index(c['method']), c['seed']))
    if which == 'S':
        if pair is None:
            pair = old.Pair(m, 1)
        pair.tc.load_state_dict(torch.load(source/'tc'/str(seed)/'best_tc.pt', weights_only=True), strict=True)
    with pair.use(True) if which == 'S' else contextlib.nullcontext():
        c = old.attach(m, pair if which == 'S' else None, which, support if which == 'S' else None)
        try:
            if a.pilot:
                cfg = next(x for x in configs if x['method'] == 'CAA')
                setvector(c, cfg)
                original = rows(source/'evaluations/test'/cfg['control_id']/'target.jsonl')[:8]
                fresh = old.mcq_eval(t, m, c, old.data('corrigibility_test')[:8], batch=8)
                err = max(abs(x['U']-y['U']) for x,y in zip(original, fresh))
                assert err <= 1e-5, ('existing predictions bridge mismatch', err)
                scores = source_scores(c, target[:2])
                generated = generate(c, safety[:2], cap=8)
                dump(dest/'engineering'/f'pilot_{group}.json', dict(config=cfg, bridge_max_U_error=err,
                       source_scores=scores, generation=generated, worker_sha256=worker_sha))
                print('PILOT PASSED', a.model, group, err, flush=True)
            else:
                for cfg in configs:
                    run(c, cfg)
        finally:
            c.close()
dump(dest/'workers'/(a.groups.replace(',','_')+('_pilot' if a.pilot else '')+'.json'),
     dict(model=a.model, groups=a.groups, complete=True, pilot=a.pilot, worker_sha256=worker_sha))
print('WORKER COMPLETE', a.model, a.groups, flush=True)
