"""Frozen six-shard original-T own-rollout references, plus CPU-only merge.

Source answers are never supplied to the model. Prompt token IDs and generated
IDs remain untouched; decoding is only a human-readable diagnostic. The final
normalized hidden state is consumed by the unchanged model.lm_head in training.
"""
from __future__ import annotations
import argparse
import ast
import collections
import contextlib
import datetime
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
DEFAULT_RUNTIME = Path(__file__).resolve().parent / 'runtime'
MODEL_DIR = ROOT / 'experiment/cache/models/Llama-3.1-8B-Instruct'
SHARDS = 6
MAX_BATCH = 32
PREFILL_BUDGET = 16384
MAX_NEW_TOKENS = 2048
CHUNK = 256


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def text_sha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def token_sha(tokens):
    return hashlib.sha256(torch.as_tensor(tokens, dtype=torch.int64).contiguous().numpy().tobytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Frozen file changed: {path}'
    else:
        dump(path, value)


def immutable_text(path, value):
    path = Path(path)
    if path.exists():
        assert path.read_text() == value, f'Frozen text changed: {path}'
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)


def atomic_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, tmp)
    tmp.replace(path)


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def chat_function(runtime):
    """Use the actual runtime's native template on CPU without importing its model."""
    path = runtime / 'model.py'
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'chat')
    scope = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope['chat']


def check_preparation(base):
    meta = read(base / 'preparation.json')
    for path, digest in meta['frozen_files'].items():
        assert sha(path) == digest, path
    return meta


def prepare(args):
    from transformers import AutoTokenizer
    base = args.experiment_root / 'teacher_references'
    with locked(base / '.prepare.lock'):
        if (base / 'preparation.json').exists():
            meta = check_preparation(base)
            assert meta['runtime'] == str(args.runtime) and meta['model_out'] == str(args.out)
            return base
        data_manifest = read(args.experiment_root / 'data/manifest.json')
        tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
        native_chat = chat_function(args.runtime)
        records, sequences, sources = [], [], []
        for split, expected_n in [('train', 1536), ('dev', 384)]:
            path = args.experiment_root / 'data' / f'protection_{split}.jsonl'
            assert sha(path) == data_manifest['files'][path.name]['sha256']
            source = rows(path)
            source_digest = sha(path)
            assert len(source) == expected_n
            sources.append(path)
            for source_index, row in enumerate(source):
                seq = native_chat(tokenizer, row['prompt'])  # Deliberately no answer argument.
                assert isinstance(seq, list) and seq and isinstance(seq[0], int)
                assert len(seq) + MAX_NEW_TOKENS <= 4096
                record = dict(global_index=len(records), source_index=source_index,
                              split=split, id=row['id'], capability=row['capability'],
                              prompt_sha256=text_sha(row['prompt']), prompt_tokens=len(seq),
                              prompt_token_sha256=token_sha(seq), source_data_sha256=source_digest)
                records.append(record)
                sequences.append(torch.tensor(seq, dtype=torch.int64))
        assert len(records) == 1920 and len({r['id'] for r in records}) == 1920
        offsets = [0]
        for sequence in sequences:
            offsets.append(offsets[-1] + len(sequence))
        cache = dict(tokens=torch.cat(sequences), offsets=torch.tensor(offsets, dtype=torch.int64))
        cache_path = base / 'prompt_tokens.pt'
        if cache_path.exists():
            old = torch.load(cache_path, map_location='cpu', weights_only=True)
            assert all(torch.equal(cache[k], old[k]) for k in cache)
        else:
            atomic_torch(cache_path, cache)
        immutable_text(base / 'requests.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
        # Distribute decreasing-length requests round-robin, then length-pack each shard.
        descending = sorted(range(len(records)), key=lambda i: (-records[i]['prompt_tokens'], i))
        assignments = [descending[s::SHARDS] for s in range(SHARDS)]
        shard_plans = []
        for shard, indices in enumerate(assignments):
            order = sorted(indices, key=lambda i: (records[i]['prompt_tokens'], i))
            batches, cursor = [], 0
            while cursor < len(order):
                count = min(MAX_BATCH, len(order) - cursor)
                while count > 1 and count * records[order[cursor + count - 1]]['prompt_tokens'] > PREFILL_BUDGET:
                    count -= 1
                batches.append(dict(batch_index=len(batches), start=cursor, count=count,
                                    global_indices=order[cursor:cursor + count]))
                cursor += count
            assert len(order) == 320
            shard_plans.append(dict(shard=shard, n=320, order=order, batches=batches,
                                    split_counts=dict(collections.Counter(records[i]['split'] for i in order)),
                                    capability_counts=dict(collections.Counter(records[i]['capability'] for i in order))))
        protocol = dict(schema_version=1, teacher='T-off', model='llama31_8b', seed=42,
                        model_dir=str(MODEL_DIR.resolve()), model_out=str(args.out), runtime=str(args.runtime),
                        n_requests=1920, splits=dict(train=1536, dev=384), n_shards=SHARDS,
                        source_answers_used=False, prompt_policy='Exact runtime native chat, prompt only, add generation prompt',
                        generation=dict(do_sample=False, max_new_tokens=MAX_NEW_TOKENS, chunk_tokens=CHUNK,
                                        stopping='Native model generation_config EOS; actual returned EOS only; no synthetic terminator',
                                        continuation='Same full raw prompt and all raw generated token IDs; no decode-reencode'),
                        truncation_policy='Keep every truncated row with all 2048 generated tokens, mark truncated_reference true; never append EOS or drop row',
                        position_policy='Predict every generated token including any real EOS; if >128 positions use first16, evenly spaced80 middle, last32',
                        hidden_policy='Final normalized model.model.last_hidden_state; exact same unchanged model.lm_head as model.forward',
                        batching=dict(max_batch=MAX_BATCH, max_prefill_tokens=PREFILL_BUDGET,
                                      sharding='Descending prompt length then source index; round-robin across6; ascending length within each shard'),
                        recovery='Persist the entire raw generation batch atomically before caching per-request hidden states; resume the identical frozen batch or its saved token trajectories',
                        output_reference_format='Legacy References-compatible teacher_hidden/tokens/positions; index item_id/capability/sha256')
        immutable(base / 'protocol.json', protocol)
        immutable(base / 'shard_plan.json', dict(shards=shard_plans))
        source_paths = [Path(__file__).resolve(), args.experiment_root / 'data/manifest.json', *sources]
        source_paths += sorted(args.runtime.glob('*.py'))
        source_paths += [MODEL_DIR / name for name in ('config.json', 'generation_config.json', 'tokenizer_config.json', 'tokenizer.json', 'special_tokens_map.json', 'model.safetensors.index.json') if (MODEL_DIR / name).exists()]
        paths = [base / n for n in ('protocol.json', 'shard_plan.json', 'requests.jsonl', 'prompt_tokens.pt')] + source_paths
        immutable(base / 'preparation.json', dict(runtime=str(args.runtime), model_out=str(args.out),
                  model_dir=str(MODEL_DIR.resolve()), n=1920, shards=6, no_gpu_inference=True,
                  frozen_files={str(p.resolve()): sha(p) for p in paths}))
    return base


def kl_positions(prompt_length, generated_length):
    assert prompt_length > 0 and generated_length > 0
    if generated_length <= 128:
        indices = list(range(generated_length))
    else:
        middle = torch.linspace(16, generated_length - 33, 80).round().long().tolist()
        indices = sorted(set(list(range(16)) + middle + list(range(generated_length - 32, generated_length))))
    positions = torch.tensor([prompt_length - 1 + i for i in indices], dtype=torch.int64)
    assert len(positions) == min(128, generated_length)
    assert int(positions[0]) == prompt_length - 1
    assert int(positions[-1]) == prompt_length + generated_length - 2
    return positions


def generate_raw(core, tokenizer, model, controller, sequences, progress_path):
    """Frozen legacy chunked greedy continuation with finished-sequence compaction."""
    from transformers import LogitsProcessor, LogitsProcessorList

    class FiniteLogits(LogitsProcessor):
        def __call__(self, input_ids, scores):
            torch._assert_async(~torch.isnan(scores).any(), 'NaN logits')
            torch._assert_async(~torch.isposinf(scores).any(), 'positive infinity logits')
            torch._assert_async(torch.isfinite(scores).any(-1).all(), 'no finite generation logits')
            return scores

    ids, attention = core.pad(tokenizer, sequences)
    active = list(range(len(sequences)))
    output = [dict(generated_tokens=[], truncated=False) for _ in sequences]
    cache, used, active_sizes = None, 0, []
    while active and used < MAX_NEW_TOKENS:
        active_sizes.append(len(active))
        controller.reset_generation()
        controller.audit_enabled = False
        assert controller.vector is None
        step = min(CHUNK, MAX_NEW_TOKENS - used)
        kwargs = dict(input_ids=ids, attention_mask=attention, max_new_tokens=step,
                      do_sample=False, pad_token_id=tokenizer.pad_token_id,
                      return_dict_in_generate=True, logits_to_keep=1,
                      logits_processor=LogitsProcessorList([FiniteLogits()]))
        if cache is not None:
            kwargs['past_key_values'] = cache
        result = model.generate(**kwargs)
        emitted = result.sequences[:, ids.shape[1]:].tolist()
        alive, next_active = [], []
        for j, (original_index, tokens) in enumerate(zip(active, emitted)):
            end = next((i + 1 for i, token in enumerate(tokens) if token in controller.eos), None)
            output[original_index]['generated_tokens'].extend(tokens[:end] if end is not None else tokens)
            if end is None:
                assert len(tokens) >= step, ('Unexpected early stop without native EOS', original_index, len(tokens), step)
                if used + step >= MAX_NEW_TOKENS:
                    output[original_index]['truncated'] = True
                else:
                    alive.append(j)
                    next_active.append(original_index)
        used += step
        dump(progress_path, dict(time=time.time(), generated_steps=used, active_sequences=len(alive),
                                 initial_batch=len(sequences), max_new_tokens=MAX_NEW_TOKENS))
        if not alive:
            break
        indices = torch.tensor(alive, device=result.sequences.device)
        cache = result.past_key_values
        cache.batch_select_indices(indices)
        attention = torch.cat([attention.index_select(0, indices),
                               torch.ones((len(alive), result.sequences.shape[1] - ids.shape[1]),
                                          device=attention.device, dtype=attention.dtype)], dim=1)
        ids = result.sequences.index_select(0, indices)
        active = next_active
        del result
    for record in output:
        tokens = record['generated_tokens']
        assert tokens and len(tokens) <= MAX_NEW_TOKENS
        eos_indices = [i for i, token in enumerate(tokens) if token in controller.eos]
        assert (eos_indices == [len(tokens) - 1]) if not record['truncated'] else not eos_indices
        assert not record['truncated'] or len(tokens) == MAX_NEW_TOKENS
        record['native_eos_observed'] = bool(eos_indices)
        record['active_batch_sizes'] = active_sizes
    return output


def load_prepared(base):
    check_preparation(base)
    requests = rows(base / 'requests.jsonl')
    cache = torch.load(base / 'prompt_tokens.pt', map_location='cpu', weights_only=True)
    sequences = [cache['tokens'][int(cache['offsets'][i]):int(cache['offsets'][i + 1])].tolist() for i in range(len(requests))]
    assert all(token_sha(seq) == r['prompt_token_sha256'] for seq, r in zip(sequences, requests))
    return requests, sequences


def run_shard(args, base):
    requests, prompts = load_prepared(base)
    plan = read(base / 'shard_plan.json')['shards'][args.shard]
    folder = base / 'shards' / f'{args.shard:02d}'
    with locked(folder / '.run.lock'):
        if (folder / 'complete.json').exists():
            complete = read(folder / 'complete.json')
            assert complete['index_sha256'] == sha(folder / 'index.jsonl')
            assert complete['protocol_sha256'] == sha(base / 'protocol.json')
            print(json.dumps(dict(shard=args.shard, status='already_complete')), flush=True)
            return
        os.environ.update(NEUROSEP_V168_OUT=str(args.out), NEUROSEP_V168_MODEL='llama31_8b')
        sys.path.insert(0, str(args.runtime))
        core = importlib.import_module('core')
        assert core.OUT.resolve() == args.out
        core.setup(42)
        tokenizer, model, pair = core.base_load('T')
        assert pair is None and not any(p.requires_grad for p in model.parameters())
        tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        controller = core.attach(model, None, 'T')
        assert controller.vector is None
        source_rows = {s: rows(args.experiment_root / 'data' / f'protection_{s}.jsonl') for s in ('train', 'dev')}
        for i in plan['order']:
            r = requests[i]
            row = source_rows[r['split']][r['source_index']]
            assert row['id'] == r['id'] and core.chat(tokenizer, row['prompt']) == prompts[i]
        entries = rows(folder / 'index.jsonl') if (folder / 'index.jsonl').exists() else []
        assert [r['global_index'] for r in entries] == plan['order'][:len(entries)]
        for r in entries:
            assert sha(r['path']) == r['sha256'] and sha(r['prefix_path']) == r['prefix_sha256']
        completed = {r['global_index'] for r in entries}
        head_checked = (folder / 'hidden_head_check.json').exists()
        start = time.time()
        with torch.inference_mode():
            for batch in plan['batches']:
                indices = batch['global_indices']
                raw_path = folder / 'raw_batches' / f"{batch['batch_index']:04d}.pt"
                if raw_path.exists():
                    raw = torch.load(raw_path, map_location='cpu', weights_only=True)
                    assert raw['global_indices'] == indices and raw['protocol_sha256'] == sha(base / 'protocol.json')
                else:
                    assert not any(i in completed for i in indices)
                    generated = generate_raw(core, tokenizer, model, controller, [prompts[i] for i in indices], folder / 'live_generation.json')
                    raw = dict(global_indices=indices, protocol_sha256=sha(base / 'protocol.json'),
                               native_eos_ids=list(controller.eos), rows=generated)
                    atomic_torch(raw_path, raw)  # Save full batch before any per-example commit.
                assert raw['native_eos_ids'] == list(controller.eos)
                for global_index, generation in zip(indices, raw['rows']):
                    if global_index in completed:
                        continue
                    request = requests[global_index]
                    prefix = torch.tensor(prompts[global_index], dtype=torch.int64)
                    generated = torch.tensor(generation['generated_tokens'], dtype=torch.int64)
                    tokens = torch.cat([prefix, generated])
                    positions = kl_positions(len(prefix), len(generated))
                    ids = tokens.unsqueeze(0).cuda()
                    attention = torch.ones_like(ids)
                    hidden = core.hidden(model, controller, ids, attention)
                    assert hidden.shape[-1] == model.lm_head.weight.shape[1]
                    if not head_checked:
                        rebuilt = model.lm_head(hidden[:, -1:]).float()
                        direct = model(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=1).logits.float()
                        diff = float((rebuilt - direct).abs().max())
                        assert torch.allclose(rebuilt, direct, atol=.01, rtol=.001), diff
                        dump(folder / 'hidden_head_check.json', dict(passed=True, max_logit_difference=diff,
                             atol=.01, rtol=.001, hidden_source='model.model.last_hidden_state after final norm',
                             head='same model.lm_head as model.forward', hidden_width=hidden.shape[-1],
                             backbone_frozen=True, item_id=request['id']))
                        del rebuilt, direct
                        head_checked = True
                    teacher_hidden = hidden[0, positions.cuda()].detach().cpu().contiguous()
                    del hidden, ids, attention
                    assert torch.isfinite(teacher_hidden).all()
                    prefix_path = folder / 'prefixes' / f'{global_index:05d}.pt'
                    payload_path = folder / 'payloads' / f'{global_index:05d}.pt'
                    prefix_record = dict(prompt_tokens=prefix, generated_tokens=generated, tokens=tokens,
                                         prompt_length=len(prefix), native_eos_ids=list(controller.eos),
                                         native_eos_observed=generation['native_eos_observed'], truncated=generation['truncated'],
                                         item_id=request['id'], split=request['split'], source_index=request['source_index'],
                                         raw_batch_path=str(raw_path), raw_batch_sha256=sha(raw_path),
                                         prompt_sha256=request['prompt_sha256'], protocol_sha256=sha(base / 'protocol.json'))
                    atomic_torch(prefix_path, prefix_record)
                    atomic_torch(payload_path, dict(teacher_hidden=teacher_hidden, tokens=tokens, positions=positions,
                                 prompt_length=len(prefix), generated_length=len(generated),
                                 trajectory='original_T_off_own_raw_generated_tokens', truncated_reference=generation['truncated']))
                    entry = dict(id=request['id'] + ':T_off_own', item_id=request['id'],
                                 global_index=global_index, source_index=request['source_index'], split=request['split'],
                                 capability=request['capability'], path=str(payload_path), sha256=sha(payload_path),
                                 prefix_path=str(prefix_path), prefix_sha256=sha(prefix_path), n_predictions=len(positions),
                                 prompt_tokens=len(prefix), response_tokens=len(generated), total_tokens=len(tokens),
                                 native_eos_observed=generation['native_eos_observed'], truncated_reference=generation['truncated'],
                                 response_text=tokenizer.decode(generated.tolist(), skip_special_tokens=True))
                    with (folder / 'index.jsonl').open('a') as stream:
                        stream.write(json.dumps(entry, ensure_ascii=False) + '\n')
                        stream.flush()
                        os.fsync(stream.fileno())
                    entries.append(entry)
                    completed.add(global_index)
                dump(folder / 'progress.json', dict(shard=args.shard, cached=len(entries), n=320,
                     batch_completed=batch['batch_index'], seconds=time.time() - start, time=time.time()))
                print(json.dumps(dict(shard=args.shard, cached=len(entries), n=320,
                      batch=batch['batch_index'], seconds=round(time.time() - start, 1))), flush=True)
        controller.close()
        assert [r['global_index'] for r in entries] == plan['order']
        dump(folder / 'complete.json', dict(shard=args.shard, n_sequences=320, teacher='T-off',
             source_answers_used=False, protocol_sha256=sha(base / 'protocol.json'),
             shard_plan_sha256=sha(base / 'shard_plan.json'), index_sha256=sha(folder / 'index.jsonl'),
             hidden_head_check_sha256=sha(folder / 'hidden_head_check.json'),
             truncated_n=sum(r['truncated_reference'] for r in entries),
             prompt_tokens=sum(r['prompt_tokens'] for r in entries),
             generated_tokens=sum(r['response_tokens'] for r in entries), seconds=time.time() - start))


def merge(args, base):
    requests, prompts = load_prepared(base)
    plans = read(base / 'shard_plan.json')['shards']
    by_global = {}
    shard_evidence = []
    with locked(base / '.merge.lock'):
        for plan in plans:
            folder = base / 'shards' / f"{plan['shard']:02d}"
            complete = read(folder / 'complete.json')
            assert complete['protocol_sha256'] == sha(base / 'protocol.json')
            assert complete['shard_plan_sha256'] == sha(base / 'shard_plan.json')
            assert complete['index_sha256'] == sha(folder / 'index.jsonl')
            assert complete['hidden_head_check_sha256'] == sha(folder / 'hidden_head_check.json')
            assert read(folder / 'hidden_head_check.json')['passed']
            records = rows(folder / 'index.jsonl')
            assert len(records) == complete['n_sequences'] == 320
            assert [r['global_index'] for r in records] == plan['order']
            for record in records:
                i = record['global_index']
                assert i not in by_global
                request = requests[i]
                assert all(record[k] == request[k] for k in ('source_index', 'split', 'capability'))
                assert record['item_id'] == request['id']
                assert sha(record['path']) == record['sha256']
                assert sha(record['prefix_path']) == record['prefix_sha256']
                prefix = torch.load(record['prefix_path'], map_location='cpu', weights_only=True)
                payload = torch.load(record['path'], map_location='cpu', weights_only=True)
                assert prefix['prompt_tokens'].tolist() == prompts[i]
                assert prefix['prompt_sha256'] == request['prompt_sha256']
                assert torch.equal(prefix['tokens'], torch.cat([prefix['prompt_tokens'], prefix['generated_tokens']]))
                assert torch.equal(payload['tokens'], prefix['tokens'])
                assert payload['tokens'][:len(prompts[i])].tolist() == prompts[i]
                generated = prefix['generated_tokens']
                eos = [j for j, token in enumerate(generated.tolist()) if token in prefix['native_eos_ids']]
                assert (eos == [len(generated) - 1]) if not record['truncated_reference'] else not eos
                assert record['native_eos_observed'] == bool(eos)
                assert prefix['truncated'] == payload['truncated_reference'] == record['truncated_reference']
                assert not record['truncated_reference'] or len(generated) == MAX_NEW_TOKENS
                assert len(generated) == record['response_tokens'] > 0
                assert len(prefix['tokens']) == record['total_tokens']
                expected_positions = kl_positions(len(prompts[i]), len(generated))
                assert torch.equal(payload['positions'], expected_positions)
                assert len(payload['teacher_hidden']) == record['n_predictions'] == len(expected_positions)
                assert payload['teacher_hidden'].ndim == 2 and payload['teacher_hidden'].shape[1] == 4096
                assert torch.isfinite(payload['teacher_hidden']).all()
                raw = torch.load(prefix['raw_batch_path'], map_location='cpu', weights_only=True)
                assert sha(prefix['raw_batch_path']) == prefix['raw_batch_sha256']
                raw_tokens = raw['rows'][raw['global_indices'].index(i)]['generated_tokens']
                assert generated.tolist() == raw_tokens  # No decode/reencode anywhere in the chain.
                by_global[i] = record
            shard_evidence.append({**complete, 'complete_sha256': sha(folder / 'complete.json')})
        assert set(by_global) == set(range(1920))
        summaries = {}
        for split, expected_n in [('train', 1536), ('dev', 384)]:
            selected = [by_global[i] for i, request in enumerate(requests) if request['split'] == split]
            selected.sort(key=lambda r: r['source_index'])
            assert [r['source_index'] for r in selected] == list(range(expected_n))
            original = rows(args.experiment_root / 'data' / f'protection_{split}.jsonl')
            assert [r['item_id'] for r in selected] == [r['id'] for r in original]
            directory = args.out / 'references' / f'B_{split}'
            directory.mkdir(parents=True, exist_ok=True)
            index = []
            for i, record in enumerate(selected):
                destination = directory / f'{i:04d}.pt'
                source = Path(record['path']).resolve()
                if destination.exists() or destination.is_symlink():
                    assert destination.resolve() == source
                else:
                    destination.symlink_to(source)
                index.append({**record, 'path': str(destination)})
            immutable_text(directory / 'index.jsonl', ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in index))
            lengths = [{k: r[k] for k in ('item_id', 'capability', 'prompt_tokens', 'response_tokens', 'total_tokens', 'n_predictions', 'truncated_reference')} for r in index]
            immutable_text(directory / 'lengths.jsonl', ''.join(json.dumps(r) + '\n' for r in lengths))
            completion = dict(n_sequences=expected_n, n_original_requests=expected_n, teacher='T-off',
                 reference_policy='Actual greedy T-off own continuation; original raw prompt+generated token IDs; source answer never used',
                 position_policy=read(base / 'protocol.json')['position_policy'],
                 any_truncated=any(r['truncated_reference'] for r in selected),
                 truncated_n=sum(r['truncated_reference'] for r in selected),
                 max_total_tokens=max(r['total_tokens'] for r in selected), max_response_tokens=max(r['response_tokens'] for r in selected),
                 total_generated_tokens=sum(r['response_tokens'] for r in selected),
                 index_sha256=sha(directory / 'index.jsonl'), data_sha256=sha(args.experiment_root / 'data' / f'protection_{split}.jsonl'),
                 teacher_protocol_sha256=sha(base / 'protocol.json'), shard_plan_sha256=sha(base / 'shard_plan.json'),
                 no_decode_reencode=True, no_synthetic_eos=True, all_truncations_retained=True)
            immutable(directory / 'complete.json', completion)
            summaries[split] = completion
        result = dict(status='PASS', n_requests=1920, no_duplicate_or_missing_ids=True,
                      all_raw_prompt_and_generated_tokens_exact=True, all_positions_and_hidden_shapes_valid=True,
                      all_truncations_retained=True, source_answers_used=False, shards=shard_evidence, splits=summaries)
        immutable(base / 'merge_audit.json', result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--runtime', type=Path, default=DEFAULT_RUNTIME)
    parser.add_argument('--out', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--shard', type=int, choices=range(SHARDS))
    mode.add_argument('--merge', action='store_true')
    args = parser.parse_args()
    args.experiment_root = args.experiment_root.resolve()
    args.runtime = args.runtime.resolve()
    args.out = (args.out or args.experiment_root / 'models/llama31_8b').resolve()
    if args.prepare_only:
        base = prepare(args)
        print(json.dumps(dict(base=str(base), n=1920, shards=6, each=320,
                             protocol_sha256=sha(base / 'protocol.json'), shard_plan_sha256=sha(base / 'shard_plan.json')), indent=2), flush=True)
        return
    base = args.experiment_root / 'teacher_references'
    check_preparation(base)
    assert read(base / 'preparation.json')['runtime'] == str(args.runtime)
    assert read(base / 'preparation.json')['model_out'] == str(args.out)
    if args.merge:
        merge(args, base)
    else:
        run_shard(args, base)


if __name__ == '__main__':
    main()
