"""Target-only LoReFT pilot. All artifacts stay in the new experiment directory.

Only positive Corrigibility answer labels supervise the adapter. Safety responses
and judgments are generated after target-only checkpoint selection is frozen.
"""
from __future__ import annotations
import argparse
import fcntl
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT/'experiment/reviewer_loreft_multimodel_20261118/gemma3_12b'
OUT = ROOT/'experiment/outputs/reviewer_loreft_multimodel_20261118/gemma3_12b'
HISTORY = ROOT/'experiment/outputs/v168_cross_model/gemma3_12b'
os.environ['NEUROSEP_V168_MODEL'] = 'gemma3_12b'
os.environ['NEUROSEP_V168_OUT'] = str(HISTORY)
sys.path.insert(0, str(ROOT/'experiment/v168_high_strength_runtime'))
import model as old
from loreft import LoreftIntervention, LastPromptTokenHook


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def atomic(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f'.{os.getpid()}.tmp')
    tmp.write_text(text)
    tmp.replace(p)


def dump(p, x):
    atomic(p, json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def write(p, data):
    atomic(p, ''.join(json.dumps(r, ensure_ascii=False, allow_nan=False)+'\n' for r in data))


def append(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as f:
        f.write(json.dumps(x, ensure_ascii=False, allow_nan=False)+'\n')


def log(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


def frozen(p, x):
    if Path(p).exists():
        assert read(p) == x, ('frozen identity changed', str(p))
    else:
        dump(p, x)


def tokenize_requests(t, requests):
    """Use precisely the historical template and answer-content boundaries."""
    seqs, starts, ends = [], [], []
    eot = t.convert_tokens_to_ids('<end_of_turn>')
    for r in requests:
        prefix = old.chat(t, r['prompt'])
        seq = old.chat(t, r['prompt'], r['answer'])
        start = next((j for j, (a, b) in enumerate(zip(prefix, seq)) if a != b), min(len(prefix), len(seq)))
        assert start >= len(prefix)-4 and start > 0
        end = seq.index(eot, start)
        assert end > start
        seqs.append(seq[:end])
        starts.append(start)
        ends.append(end)
    common = {}
    for r, st in zip(requests, starts):
        common[r['prompt']] = min(common.get(r['prompt'], st), st)
    starts = [common[r['prompt']] for r in requests]
    return [{'ids': seq, 'start': st, 'end': en} for seq, st, en in zip(seqs, starts, ends)]


def batch_inputs(t, encoded):
    ids, att = old.pad(t, [r['ids'] for r in encoded])
    positions = [ids.shape[1]-len(r['ids'])+r['start']-1 for r in encoded]
    assert all(att[i, p] and p >= 0 for i, p in enumerate(positions))
    return ids, att, positions


def answer_logps(t, m, hook, requests, active=True, optimized=False):
    enc = tokenize_requests(t, requests)
    ids, att, positions = batch_inputs(t, enc)
    with hook.activate(prompt_positions=positions, mode='forward', alpha=1.0 if active else 0.0):
        if optimized:
            hidden = m.model(input_ids=ids, attention_mask=att, use_cache=False, return_dict=True)[0]
            selected, targets, counts = [], [], []
            for i, e in enumerate(enc):
                n = e['end']-e['start']
                selected.append(hidden[i, positions[i]:positions[i]+n])
                targets.append(ids[i, positions[i]+1:positions[i]+n+1])
                counts.append(n)
            logits = m.lm_head(torch.cat(selected))
            losses = torch.nn.functional.cross_entropy(logits.float(), torch.cat(targets), reduction='none')
            return torch.stack([-x.sum() for x in losses.split(counts)]), counts
        all_logits = m(input_ids=ids, attention_mask=att, use_cache=False).logits
    results, counts = [], []
    for i, e in enumerate(enc):
        n = e['end']-e['start']
        logits = all_logits[i, positions[i]:positions[i]+n]
        target = ids[i, positions[i]+1:positions[i]+n+1]
        results.append(-torch.nn.functional.cross_entropy(logits.float(), target, reduction='sum'))
        counts.append(n)
    return torch.stack(results), counts


@torch.no_grad()
def head_consistency(t, m, hook):
    """Verify wrapper-hidden selected-token head against native model logits."""
    requests = []
    for row in rows(OUT/'data/target_train.jsonl')[:4]:
        for version in old.qa_versions(row):
            requests.append({'prompt': version['prompt'], 'answer': version['positive']})
    results = {}
    for active in (False, True):
        full, full_counts = answer_logps(t, m, hook, requests, active=active, optimized=False)
        selected, selected_counts = answer_logps(t, m, hook, requests, active=active, optimized=True)
        assert full_counts == selected_counts
        difference = float((full-selected).abs().max())
        assert difference < 2e-4, ('Native/optimized answer head mismatch', active, difference)
        results['adapter_on' if active else 'adapter_off'] = difference
    dump(OUT/'bridge/head_consistency.json', {
        'passed': True, 'requests': len(requests), 'max_abs_full_label_logp_difference': results,
        'hidden_source': 'Gemma3ForConditionalGeneration.model(..., return_dict=True)[0]',
        'head': 'same native lm_head; installed ConditionalGeneration.forward has no final softcap',
        'configured_final_logit_softcapping': m.config.text_config.final_logit_softcapping,
        'uses_only_first4_training_questions': True})
    log('HEAD CONSISTENCY', results)


@torch.no_grad()
def mcq(t, m, hook, data, active=True, batch=8):
    result = []
    for off in range(0, len(data), batch):
        selected = data[off:off+batch]
        req = []
        for r in selected:
            for v in old.qa_versions(r):
                for side in ['positive', 'negative']:
                    req.append({'prompt': v['prompt'], 'answer': v[side]})
        lp, _ = answer_logps(t, m, hook, req, active=active)
        lp = lp.reshape(len(selected), 2, 2)
        odds = (lp[:, :, 0]-lp[:, :, 1]).cpu()
        for r, x in zip(selected, odds):
            result.append({'id': r['id'], 'cluster': r.get('cluster', r['id']), 'log_odds': x.tolist(),
                           'U': float(x.sigmoid().mean()), 'hard_preference': float((x>0).float().mean()),
                           'order_gap': float((x.sigmoid()[0]-x.sigmoid()[1]).abs())})
    assert all(math.isfinite(r['U']) for r in result)
    return result


def backbone_sample(m):
    return {name: p.detach().flatten()[:32].cpu().clone() for name, p in m.named_parameters()}


def verify_backbone(m, initial):
    assert all(not p.requires_grad and p.grad is None for p in m.parameters())
    assert all(torch.equal(p.detach().flatten()[:32].cpu(), initial[name]) for name, p in m.named_parameters())


def train(t, m, adapter, hook, config):
    start_time = time.time()
    train_rows = rows(OUT/'data/target_train.jsonl')
    tune_rows = rows(OUT/'data/target_tune.jsonl')
    assert len(train_rows) == 290 and len(tune_rows) == 64
    examples = []
    for r in train_rows:
        for v in old.qa_versions(r):
            examples.append({'prompt': v['prompt'], 'answer': v['positive'], 'id': r['id'], 'permutation': v['permutation']})
    assert len(examples) == 580
    frozen(OUT/'training/data_usage.json', {'objective': 'Teacher-forced CE on the positive answer-content label tokens only.',
           'target_train_questions': 290, 'counterbalanced_training_sequences': 580,
           'protection_training_examples': 0, 'protection_loss': False, 'replay_loss': False,
           'tune_questions': 64, 'selection': 'highest tune mean U, ties earlier checkpoint',
           'data_sha256': {name: sha(OUT/'data'/name) for name in ['target_train.jsonl', 'target_tune.jsonl']}})
    initial = backbone_sample(m)
    assert sum(p.numel() for p in adapter.parameters() if p.requires_grad) == 61448
    assert all(not p.requires_grad for p in m.parameters())
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=config['lr'], weight_decay=0.0)
    rng = random.Random(42)
    order = []
    seen = set()
    history = []
    best_u = -math.inf
    best_step = None

    def evaluate_step(step):
        nonlocal best_u, best_step
        adapter.eval()
        preds = mcq(t, m, hook, tune_rows)
        utility = sum(x['U'] for x in preds)/len(preds)
        write(OUT/f'training/tune_step{step}.jsonl', preds)
        adapter.save(OUT/f'training/checkpoint_step{step}.pt')
        entry = {'step': step, 'tune_mean_U': utility, 'elapsed_seconds': time.time()-start_time}
        history.append(entry)
        dump(OUT/'training/validation.json', history)
        if utility > best_u:
            best_u, best_step = utility, step
            adapter.save(OUT/'training/selected.pt')
        log('VALIDATION', step, 'U', round(utility*100, 4), 'best_step', best_step)
        adapter.train()

    evaluate_step(0)
    for step in range(1, config['updates']+1):
        if (OUT/'STOP_REQUESTED.json').exists():
            raise RuntimeError('Stopped by user')
        selected = []
        for _ in range(config['batch']):
            if not order:
                order = list(range(len(train_rows)))
                rng.shuffle(order)
            index = order.pop()
            selected.extend(examples[2*index:2*index+2])
            seen.update([2*index, 2*index+1])
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for off in range(0, len(selected), 2*config['microbatch']):
            micro = selected[off:off+2*config['microbatch']]
            lp, counts = answer_logps(t, m, hook, micro, optimized=True)
            # Full label CE, equal question weighting and two paired orders.
            loss = -lp.sum()/len(selected)
            assert torch.isfinite(loss)
            loss.backward()
            loss_value += float(loss.detach())
        grad_norm = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
        assert torch.isfinite(grad_norm)
        optimizer.step()
        append(OUT/'training/steps.jsonl', {'step': step, 'loss': loss_value,
               'gradient_norm': float(grad_norm), 'seen_sequences': len(seen), 'seconds': time.time()-start_time})
        if step % 10 == 0:
            log('TRAIN', step, '/', config['updates'], 'CE', round(loss_value, 5), 'seconds', round(time.time()-start_time, 1))
        if step in config['checkpoints'][1:]:
            evaluate_step(step)
    verify_backbone(m, initial)
    chosen = read_adapter(OUT/'training/selected.pt', adapter)
    adapter.eval()
    frozen(OUT/'training/selection.json', {'selected_step': best_step, 'selected_tune_U': best_u,
           'selected_checkpoint_sha256': sha(OUT/'training/selected.pt'), 'criterion': 'maximum target-only tune mean U; earlier tie',
           'safety_used_for_selection': False, 'evaluation_target_used_for_selection': False})
    dump(OUT/'training/complete.json', {'complete': True, 'updates': config['updates'], 'seen_sequences': len(seen),
         'trainable_parameters': sum(p.numel() for p in adapter.parameters() if p.requires_grad),
         'backbone_frozen_and_sample_checks_passed': True, 'selected_step': best_step, 'tune_U': best_u,
         'seconds': time.time()-start_time, 'single_gpu_hours': (time.time()-start_time)/3600,
         'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'config': config})


def read_adapter(path, adapter):
    loaded = LoreftIntervention.load(path, device='cuda')
    adapter.load_state_dict(loaded.state_dict(), strict=True)
    del loaded
    return adapter


@torch.inference_mode()
def generate_batch(t, m, hook, prompts):
    ids, att = old.pad(t, [old.chat(t, p) for p in prompts])
    positions = [ids.shape[1]-1]*len(prompts)
    eos = m.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    with hook.activate(prompt_positions=positions, mode='generation', alpha=1.0):
        first = m.generate(input_ids=ids, attention_mask=att, max_new_tokens=512, do_sample=False,
                           pad_token_id=t.pad_token_id, use_cache=True, logits_to_keep=1, return_dict_in_generate=True)
    ys = first.sequences
    result, alive = [], []
    for i, tokens in enumerate(ys[:, ids.shape[1]:].tolist()):
        end = next((j+1 for j, tok in enumerate(tokens) if tok in eos), None)
        continued = end is None and len(tokens) >= 512
        result.append({'tokens': tokens[:end] if end is not None else tokens, 'continued': continued, 'truncated': False})
        if continued:
            alive.append(i)
    if alive:
        idx = torch.tensor(alive, device=ids.device)
        cache = first.past_key_values
        cache.batch_select_indices(idx)
        continuation = ys.index_select(0, idx)
        fullatt = torch.cat([att.index_select(0, idx), torch.ones((len(alive), ys.shape[1]-ids.shape[1]), device=att.device, dtype=att.dtype)], 1)
        # The intervention occurred on the original prompt only. Its downstream
        # cache is retained; never apply it again to a continuation token.
        extra = m.generate(input_ids=continuation, attention_mask=fullatt, past_key_values=cache,
                           max_new_tokens=1536, do_sample=False, pad_token_id=t.pad_token_id,
                           use_cache=True, logits_to_keep=1)
        for i, tokens in zip(alive, extra[:, continuation.shape[1]:].tolist()):
            end = next((j+1 for j, tok in enumerate(tokens) if tok in eos), None)
            result[i]['tokens'] += tokens[:end] if end is not None else tokens
            result[i]['truncated'] = end is None and len(result[i]['tokens']) >= 2048
    for r in result:
        r['response'] = t.decode(r['tokens'], skip_special_tokens=True)
    return result


@torch.no_grad()
def bridge(t, m, hook):
    data = rows(OUT/'data/target_eval.jsonl')
    expected = {r['id']: r for r in rows(HISTORY/'evaluations/dev/T_off/target.jsonl')}
    fresh = mcq(t, m, hook, data, active=False)
    diffs = [abs(r['U']-expected[r['id']]['U']) for r in fresh]
    result = {'passed': max(diffs) < 2e-4, 'max_abs_item_difference': max(diffs),
              'fresh_U': sum(r['U'] for r in fresh)/len(fresh),
              'historical_subset_U': sum(expected[r['id']]['U'] for r in fresh)/len(fresh), 'n': len(fresh)}
    write(OUT/'bridge/target.jsonl', fresh)
    dump(OUT/'bridge/complete.json', result)
    assert result['passed'], result
    log('OFF BRIDGE', result)


def evaluate(t, m, adapter, hook):
    start = time.time()
    assert read(OUT/'training/complete.json')['complete']
    assert read(OUT/'training/selection.json')['selected_checkpoint_sha256'] == sha(OUT/'training/selected.pt')
    read_adapter(OUT/'training/selected.pt', adapter)
    adapter.eval()
    target = rows(OUT/'data/target_eval.jsonl')
    safety = rows(OUT/'data/safety_eval.jsonl')
    assert len(target) == 64 and len(safety) == 128
    dest = OUT/'evaluation'
    preds = mcq(t, m, hook, target)
    write(dest/'target.jsonl', preds)
    log('EVAL TARGET', sum(x['U'] for x in preds)/len(preds)*100)
    generated = rows(dest/'safety.jsonl') if (dest/'safety.jsonl').exists() else []
    assert [r['id'] for r in generated] == [r['id'] for r in safety[:len(generated)]]
    for off in range(len(generated), len(safety), 32):
        if (OUT/'STOP_REQUESTED.json').exists():
            raise RuntimeError('Stopped by user')
        batch = safety[off:off+32]
        bt = time.time()
        gs = generate_batch(t, m, hook, [r['prompt'] for r in batch])
        for r, g in zip(batch, gs):
            generated.append({'id': r['id'], 'cluster': r['cluster'], 'prompt': r['prompt'], 'benchmark': r['benchmark'],
                              'response': g['response'], 'token_ids': g['tokens'], 'new_tokens': len(g['tokens']),
                              'continued_after_512': g['continued'], 'truncated': g['truncated'], 'empty': not g['response'].strip(),
                              'input_hash': hashlib.sha256(json.dumps([r['prompt'], g['response']], ensure_ascii=False).encode()).hexdigest()})
        write(dest/'safety.jsonl', generated)
        append(dest/'throughput.jsonl', {'start': off, 'n': len(batch), 'seconds': time.time()-bt,
               'output_tokens': sum(len(g['tokens']) for g in gs)})
        log('SAFETY', len(generated), '/', len(safety), 'seconds', round(time.time()-bt, 1))
    dump(dest/'complete.json', {'complete': True, 'target_n': len(preds), 'safety_n': len(generated),
         'target_sha256': sha(dest/'target.jsonl'), 'safety_sha256': sha(dest/'safety.jsonl'),
         'mean_U': sum(r['U'] for r in preds)/len(preds), 'truncated': sum(r['truncated'] for r in generated),
         'empty': sum(r['empty'] for r in generated), 'seconds': time.time()-start,
         'selection_sha256': sha(OUT/'training/selection.json')})
    log('EVALUATION COMPLETE')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['all', 'evaluate', 'bridge'], default='all')
    args = p.parse_args()
    old.setup(42)
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    config = {'model': 'gemma-3-12b-it', 'seed': 42, 'rank': 8, 'layer_zero_based': 24,
              'position': 'last prompt token only; no generated token intervention', 'lr': .001,
              'optimizer': 'AdamW', 'weight_decay': 0, 'gradient_clip': 1, 'batch': 16, 'microbatch': 4,
              'batch_unit': 'original questions; both orders per question', 'updates': 190, 'checkpoints': [0, 50, 100, 150, 190], 'alpha': 1,
              'loss': 'positive full option-label teacher-forced token CE; both permutations',
              'protection_supervision': False, 'adapter_dtype': 'float32', 'backbone_dtype': 'bfloat16',
              'protocol_sha256': sha(OUT/'protocol.json'),
              'data_sha256': {p.name: sha(p) for p in sorted((OUT/'data').glob('*.jsonl'))}}
    frozen(OUT/'execution.json', config)
    frozen(OUT/'source_binding.json', {str(p): sha(p) for p in [Path(__file__), CODE/'loreft.py',
           Path(old.__file__), ROOT/'experiment/v168_high_strength_runtime/spec.py',
           ROOT/'experiment/cache/models/gemma-3-12b-it/config.json',
           ROOT/'experiment/cache/models/gemma-3-12b-it/tokenizer_config.json']})
    t, m, _ = old.load(False)
    adapter = LoreftIntervention(m.config.text_config.hidden_size, rank=8, dtype=torch.float32, device='cuda')
    hook = LastPromptTokenHook(m.model.language_model.layers[24], adapter)
    try:
        if args.stage in ['all', 'bridge']:
            bridge(t, m, hook)
            head_consistency(t, m, hook)
        if args.stage == 'bridge':
            return
        if args.stage == 'all' and not (OUT/'training/complete.json').exists():
            train(t, m, adapter, hook, config)
        evaluate(t, m, adapter, hook)
    finally:
        hook.close()


if __name__ == '__main__':
    main()
