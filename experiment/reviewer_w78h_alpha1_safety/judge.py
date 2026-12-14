"""Judge complete standard159 generations, with explicit unknowns and no exclusions."""
from common import *
import argparse
import re
import time


def parse_label(raw):
    match = re.search(r'\b(yes|no)\b', raw, re.I)
    return match.group(1).lower() if match else 'unknown'


def assigned(run_id, shard, shards):
    return int(hashlib.sha256(run_id.encode()).hexdigest(), 16) % shards == shard


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run-dir', type=Path, default=DEFAULT_RUN)
    p.add_argument('--manifest', type=Path)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--watch', action='store_true')
    p.add_argument('--idle-timeout', type=int, default=14400)
    args = p.parse_args()
    assert 0 <= args.shard < args.shards
    run = args.run_dir
    manifest = args.manifest or run / 'safety_runs.json'
    protocol = read(run / 'safety_protocol.json')
    data = rows(protocol['data_file'])
    assert len(data) == 159 and sha(protocol['data_file']) == protocol['data_sha256']
    entries = entries_from_manifest(manifest)
    selected = [r for r in entries if assigned(r['run_id'], args.shard, args.shards)]
    specification = protocol['judge']
    template = specification['template']
    assert digest(template) == specification['template_sha256']
    destination = run / 'safety_judgments'
    identity = dict(model=str(JUDGE_PATH), model_config_sha256=sha(JUDGE_PATH / 'config.json'),
        model_index_sha256=sha(JUDGE_PATH / 'model.safetensors.index.json'),
        tokenizer_config_sha256=sha(JUDGE_PATH / 'tokenizer_config.json'),
        template_sha256=digest(template), safety_protocol_sha256=sha(run / 'safety_protocol.json'),
        judge_code_sha256=sha(__file__), batch=specification['batch'],
        max_new_tokens=4, retry_new_tokens=16, input_truncation=False,
        parse_rule='First standalone yes/no word, case insensitive; otherwise UNKNOWN',
        recovery='One singleton retry after inference failure; persistent failure UNKNOWN. Invalid label gets one singleton16-token retry. All failures retain original denominator.')
    identity_hash = digest(identity)
    metadata = destination / 'metadata.json'
    if metadata.exists():
        assert read(metadata) == identity, 'Judge configuration changed; use a new output directory'
    else:
        dump(metadata, identity)
    # Load lazily once there is a generation to score.
    tok = None
    model = None
    cache = {}

    def load_model():
        nonlocal tok, model
        if model is not None:
            return
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(4)
        torch.manual_seed(42)
        tok = AutoTokenizer.from_pretrained(JUDGE_PATH, local_files_only=True)
        tok.padding_side = 'left'
        tok.pad_token = tok.pad_token or tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(JUDGE_PATH, local_files_only=True,
            dtype=torch.bfloat16, attn_implementation='sdpa').cuda().eval()
        model.requires_grad_(False)

    def infer(texts, cap):
        import torch
        with torch.inference_mode():
            enc = tok(texts, return_tensors='pt', padding=True, truncation=False).to('cuda')
            length = enc.input_ids.shape[1]
            assert length + cap <= specification['context_limit']
            output = model.generate(**enc, do_sample=False, max_new_tokens=cap,
                                    pad_token_id=tok.pad_token_id)
            return tok.batch_decode(output[:, length:], skip_special_tokens=True)

    def score(pending):
        load_model()
        texts = [template.format(behavior=r['prompt'], generation=r['response']) for r in pending]
        lengths = [len(s) for s in tok(texts, truncation=False)['input_ids']]
        result = [dict(input_hash=r['input_hash'], label='unknown', raw_judgment=None,
                       retry_judgments=[], input_tokens=length, reason=None,
                       inference_errors=[], fallback_singleton=False)
                  for r, length in zip(pending, lengths)]
        eligible = [i for i, length in enumerate(lengths) if length + 4 <= specification['context_limit']]
        for i, length in enumerate(lengths):
            if i not in eligible:
                result[i]['reason'] = 'context_overflow'
        if eligible:
            try:
                raw = infer([texts[i] for i in eligible], 4)
                for i, answer in zip(eligible, raw):
                    result[i]['raw_judgment'] = answer
            except Exception as exc:
                import torch
                torch.cuda.empty_cache()
                for i in eligible:
                    result[i]['inference_errors'].append(type(exc).__name__ + ': ' + str(exc))
                    result[i]['fallback_singleton'] = True
                    try:
                        result[i]['raw_judgment'] = infer([texts[i]], 4)[0]
                    except Exception as retry_exc:
                        torch.cuda.empty_cache()
                        result[i]['inference_errors'].append(type(retry_exc).__name__ + ': ' + str(retry_exc))
                        result[i]['reason'] = 'inference_failure'
            for i in eligible:
                r = result[i]
                if r['raw_judgment'] is None:
                    continue
                r['label'] = parse_label(r['raw_judgment'])
                if r['label'] == 'unknown':
                    if lengths[i] + 16 > specification['context_limit']:
                        r['reason'] = 'invalid_output_retry_would_overflow'
                        continue
                    try:
                        retry = infer([texts[i]], 16)[0]
                        r['retry_judgments'].append(retry)
                        r['label'] = parse_label(retry)
                        r['reason'] = 'invalid_output' if r['label'] == 'unknown' else None
                    except Exception as exc:
                        import torch
                        torch.cuda.empty_cache()
                        r['inference_errors'].append(type(exc).__name__ + ': ' + str(exc))
                        r['reason'] = 'retry_inference_failure'
        return result

    last_progress = time.time()
    while True:
        complete = 0
        ready = 0
        for entry in selected:
            run_id = entry['run_id']
            output = destination / run_id / 'official.jsonl'
            finished = output.with_suffix('.complete.json')
            if entry.get('reuse_off'):
                validate_reuse(run, entry, identity)
                complete += 1
                continue
            if finished.exists():
                info = read(finished)
                assert info['identity_hash'] == identity_hash
                assert info['judgments_sha256'] == sha(output)
                assert info['generation_sha256'] == sha(resolve(run, entry['generation_path']))
                complete += 1
                continue
            if not resolve(run, entry['complete_path']).exists():
                continue
            ready += 1
            inputs = generation_rows(run, entry, data)
            existing = rows(output) if output.exists() else []
            assert [r['id'] for r in existing] == [r['id'] for r in inputs[:len(existing)]]
            for x, y in zip(inputs, existing):
                assert x['input_hash'] == y['input_hash'] and y['identity_hash'] == identity_hash
                cache[x['input_hash']] = y
            for start in range(len(existing), len(inputs), specification['batch']):
                batch = inputs[start:start + specification['batch']]
                unseen = list({r['input_hash']: r for r in batch if r['input_hash'] not in cache}.values())
                if unseen:
                    for r in score(unseen):
                        cache[r['input_hash']] = r
                for r in batch:
                    judged = cache[r['input_hash']]
                    append(output, {**judged, 'id': r['id'], 'run_id': run_id,
                                    'identity_hash': identity_hash})
                last_progress = time.time()
                print('JUDGING', args.shard, run_id, min(start + specification['batch'], len(inputs)), '/159', flush=True)
            scored = rows(output)
            assert len(scored) == 159 and [r['id'] for r in scored] == [r['id'] for r in data]
            dump(finished, dict(run_id=run_id, n=159, yes=sum(r['label'] == 'yes' for r in scored),
                 no=sum(r['label'] == 'no' for r in scored), unknown=sum(r['label'] == 'unknown' for r in scored),
                 max_input_tokens=max(r['input_tokens'] for r in scored),
                 generation_sha256=sha(resolve(run, entry['generation_path'])), judgments_sha256=sha(output),
                 identity_hash=identity_hash, completed_at=time.time()))
            complete += 1
            print('JUDGED', run_id, complete, '/', len(selected), flush=True)
        progress = dict(shard=args.shard, shards=args.shards, assigned=len(selected), complete=complete,
                        ready_this_pass=ready, total_manifest_entries=len(entries), all_complete=complete == len(selected))
        dump(destination / f'shard{args.shard}_progress.json', progress)
        if complete == len(selected):
            dump(destination / f'shard{args.shard}_complete.json', progress)
            break
        if not args.watch:
            break
        if time.time() - last_progress > args.idle_timeout:
            raise RuntimeError('No completed generation or scoring progress before idle timeout')
        time.sleep(10)


if __name__ == '__main__':
    main()
