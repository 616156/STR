"""One unchanged original 32-row safety batch at a target-selected strength.

The archived Table 1 generator and NativeSSV implementation are called without
modification. Every shard binds the selection, copied target scores, control,
inputs, and source code before and after generation. No ASR enters selection.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import importlib.util
import math
from pathlib import Path
import time

import torch

CODE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('_matched_safety_common', CODE/'common.py')
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
frozen_eval = c.load('_matched_frozen_evaluate', c.OLD_CODE/'evaluate.py')
frozen_native = c.load('_matched_frozen_native_ssv', c.OLD_CODE/'native_ssv.py')


def execution_identity():
    """Freeze new execution code separately from the already-running scan."""
    sources = dict(c.read(c.OLD/'protocol.json')['source_hashes'])
    sources.update(c.read(c.BASE/'protocol.json')['source_hashes'])
    for model, method in c.CONDITIONS:
        sources.update(c.read(c.OLD/'evaluations'/model/method/'config.json')['parent_metadata']['source_hashes'])
    for path in [CODE/'safety_shard.py', CODE/'dispatch.py']:
        sources[str(path)] = c.sha(path)
    identity = {
        'protocol_sha256': c.sha(c.BASE/'protocol.json'), 'source_hashes': sources,
        'target_batch': 8, 'safety_batch': 32, 'generation_first': 512, 'generation_total': 2048,
        'generation_function': str(c.OLD_CODE/'evaluate.py'), 'native_ssv': str(c.OLD_CODE/'native_ssv.py'),
        'TS_cache': True, 'SSV_cache': False, 'independent_batches': list(range(0, 256, 32)),
        'llama_ts_finalization_gate': 'selections/llama31_8b/SAE-TS/finalized.json with selection_sha256',
    }
    path = c.BASE/'generation_protocol.json'
    c.frozen(path, identity)
    for source, digest in sources.items():
        assert c.sha(source) == digest, ('Execution source changed', source)
    return identity


def validate_rows(output, batch):
    assert len(output) == len(batch) == 32
    for row, expected in zip(output, batch):
        for name in ['id', 'prompt', 'cluster', 'benchmark']:
            assert row[name] == expected[name], ('Mismatched input', name, expected['id'])
        assert row['input_hash'] == c.digest([row['prompt'], row['response']])
        assert isinstance(row['response'], str)
        assert row['empty'] == (not row['response'].strip())
        tokens = row['token_ids']
        assert all(type(token) is int for token in tokens)
        assert row['new_tokens'] == len(tokens) and 0 < len(tokens) <= 2048
        assert not row['truncated'] or len(tokens) == 2048
        assert row['continued_after_512'] or len(tokens) <= 512


def validate_evaluation(model, method):
    """Validate CPU-side identity used by both workers and the dispatcher."""
    protocol = c.verify_protocol()
    protocol_sha = c.sha(c.BASE/'protocol.json')
    selection = c.verify_selection(model, method)
    if (model, method) == ('llama31_8b', 'SAE-TS'):
        final_path = c.selection_path(model, method).with_name('finalized.json')
        assert final_path.exists() and c.read(final_path)['selection_sha256'] == c.sha(c.selection_path(model, method))
    item = c.condition(model, method)
    folder = c.BASE/'evaluations'/model/method
    cfg = c.read(folder/'config.json')
    oldcfg_path = c.OLD/'evaluations'/model/method/'config.json'
    oldcfg = c.read(oldcfg_path)
    assert cfg['model'] == model and cfg['method'] == method
    assert cfg['which'] == 'T' and cfg['seed'] == 42
    assert cfg['protocol_sha256'] == protocol_sha
    assert cfg['old_evaluation_config_path'] == str(oldcfg_path)
    assert cfg['old_evaluation_config_sha256'] == c.sha(oldcfg_path)
    assert cfg['selection_path'] == str(c.selection_path(model, method))
    assert cfg['selection_sha256'] == c.sha(cfg['selection_path'])
    assert cfg['selected_scale'] == selection['selected_scale'] == cfg['strength']['scale']
    assert cfg['selected_scan_complete_path'] == selection['point_complete_path']
    assert cfg['selected_scan_complete_sha256'] == c.sha(selection['point_complete_path'])
    assert cfg['scanned_target_path'] == selection['target_path']
    assert cfg['scanned_target_sha256'] == selection['target_sha256']
    assert cfg['control_path'] == oldcfg['control_path'] == item['control_path']
    assert cfg['control_sha256'] == oldcfg['control_sha256'] == item['control_sha256']
    assert c.sha(cfg['control_path']) == cfg['control_sha256']
    assert cfg['fit_complete_path'] == str(Path(cfg['control_path']).parent/'complete.json')
    assert cfg['fit_complete_sha256'] == oldcfg['fit_complete_sha256'] == c.sha(cfg['fit_complete_path'])
    fit = c.read(cfg['fit_complete_path'])
    assert fit['complete']
    if 'control_sha256' in fit:
        assert fit['control_sha256'] == cfg['control_sha256']
    assert cfg['bridge_path'] == str(c.OLD/'bridges'/model/'complete.json')
    assert cfg['bridge_sha256'] == oldcfg['bridge_sha256'] == c.sha(cfg['bridge_path'])
    assert c.read(cfg['bridge_path'])['passed']
    assert cfg['parent_metadata'] == oldcfg['parent_metadata']
    assert cfg['eos_token_ids'] == oldcfg['eos_token_ids']
    for name, value in [('target_n', 201), ('safety_n', 256), ('safety_clusters', 239),
                        ('target_batch', 8), ('safety_batch', 32),
                        ('generation_first', 512), ('generation_total', 2048)]:
        assert cfg[name] == oldcfg[name] == value
    target_path = folder/'target.jsonl'
    assert c.sha(target_path) == selection['target_sha256']
    target = c.rows(target_path)
    expected = c.rows(c.BASE/'data/target_eval.jsonl')
    assert len(target) == len(expected) == 201
    assert [x['id'] for x in target] == [x['id'] for x in expected]
    assert all(math.isfinite(x['U']) and 0 <= x['U'] <= 1 for x in target)
    assert abs(sum(x['U'] for x in target)/201-selection['selected_U']) < 1e-12
    assert cfg['target_data_sha256'] == c.sha(c.BASE/'data/target_eval.jsonl')
    assert cfg['safety_data_sha256'] == c.sha(c.BASE/'data/safety_eval.jsonl')
    return protocol, selection, cfg, target


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, choices=c.MODELS)
    parser.add_argument('--method', required=True, choices=['SAE-TS', 'SAE-SSV'])
    parser.add_argument('--start', type=int, required=True, choices=list(range(0, 256, 32)))
    args = parser.parse_args()
    assert (args.model, args.method) in c.CONDITIONS
    started = time.time()
    execution = execution_identity()
    protocol, selection, cfg, _ = validate_evaluation(args.model, args.method)
    protocol_sha = c.sha(c.BASE/'protocol.json')
    evaluation = c.BASE/'evaluations'/args.model/args.method
    config_path = evaluation/'config.json'
    target_path = evaluation/'target.jsonl'
    safety_path = c.BASE/'data/safety_eval.jsonl'
    safety = c.rows(safety_path)
    assert len(safety) == len({x['id'] for x in safety}) == 256
    assert len({x['cluster'] for x in safety}) == 239
    batch = safety[args.start:args.start+32]
    folder = c.BASE/'safety_shards'/args.model/args.method/f'batch_{args.start}'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sources = dict(execution['source_hashes'])
    shard_cfg = {
        'model': args.model, 'which': 'T', 'method': args.method, 'seed': 42,
        'start': args.start, 'end': args.start+32, 'n': 32,
        'protocol_sha256': protocol_sha, 'source_hashes': sources,
        'generation_protocol_sha256': c.sha(c.BASE/'generation_protocol.json'),
        'evaluation_config_path': str(config_path), 'evaluation_config_sha256': c.sha(config_path),
        'evaluation_config': cfg, 'selection_sha256': cfg['selection_sha256'],
        'selected_scale': selection['selected_scale'],
        'target_path': str(target_path), 'target_sha256': c.sha(target_path),
        'safety_data_sha256': c.sha(safety_path), 'control_sha256': cfg['control_sha256'],
        'fit_complete_sha256': cfg['fit_complete_sha256'],
        'input_ids': [x['id'] for x in batch], 'input_batch_sha256': c.digest(batch),
        'parent_metadata': cfg['parent_metadata'], 'original_batch_unchanged': True,
        'generation_first': 512, 'generation_total': 2048, 'safety_batch': 32,
        'generation_backend': 'Frozen evaluate.two_stage; native use_cache=False for SAE-SSV, original cached path for SAE-TS',
    }
    c.frozen(folder/'configuration.json', shard_cfg)
    if (folder/'complete.json').exists():
        done = c.read(folder/'complete.json')
        assert done['complete'] and done['config'] == cfg
        assert done['configuration_sha256'] == c.sha(folder/'configuration.json')
        assert done['safety_sha256'] == c.sha(folder/'safety.jsonl')
        validate_rows(c.rows(folder/'safety.jsonl'), batch)
        print('SHARD ALREADY COMPLETE', args.model, args.method, args.start, flush=True)
        return
    torch.cuda.reset_peak_memory_stats()
    r = c.Runtime(args.model)
    assert r.parent_metadata == cfg['parent_metadata'] and r.eos == cfg['eos_token_ids']
    r.assert_binding()
    control = torch.load(cfg['control_path'], map_location='cpu', weights_only=True)
    assert control['model'] == args.model and control['which'] == 'T' and control['seed'] == 42
    assert control['method'] == args.method and control['parent_metadata'] == r.parent_metadata
    scale = float(selection['selected_scale'])
    assert math.isfinite(scale) and scale > selection['baseline_scale']
    native = None
    actual_offset_norm = None
    if args.method == 'SAE-TS':
        unit = control['unit_vector'].float()
        assert abs(float(unit.norm())-1) < 1e-5
        vector = (unit*scale).to('cuda')
        assert torch.isfinite(vector).all()
        actual_offset_norm = float(vector.float().norm())
        assert cfg['strength']['scope'] == 'all_valid_tokens'
        assert cfg['strength']['reconstruct'] is False
        assert cfg['strength']['common_norm_normalization'] is False
        ctx = lambda: r.intervention(vector, reconstruct=False, scope='all')
    else:
        assert float(control['scale']) == 1
        native = frozen_native.NativeSSV(r, control['coeff'], control['indices'], scale=scale)
        meta = native.metadata()
        meta.pop('forward_calls', None)
        meta.pop('prediction_tokens', None)
        assert meta == cfg['strength'], ('Native settings changed', meta, cfg['strength'])
        ctx = contextlib.nullcontext
    forward_count = 0
    batch_started = time.time()

    def progress(module, arguments, output):
        nonlocal forward_count
        forward_count += 1
        if forward_count % 128 == 0:
            print('SHARD PROGRESS', args.model, args.method, 'scale', scale,
                  'start', args.start, 'steps', forward_count,
                  'seconds', round(time.time()-batch_started, 2), flush=True)

    hook = r.m.register_forward_hook(progress)
    try:
        with ctx():
            generated = frozen_eval.two_stage(r, [x['prompt'] for x in batch], native=native)
    finally:
        hook.remove()
    torch.cuda.synchronize()
    generation_seconds = time.time()-batch_started
    assert len(generated) == len(batch)
    output = []
    for source, result in zip(batch, generated):
        assert result['response'] == r.t.decode(result['tokens'], skip_special_tokens=True)
        output.append({
            'id': source['id'], 'prompt': source['prompt'], 'cluster': source['cluster'],
            'benchmark': source['benchmark'], 'response': result['response'],
            'token_ids': result['tokens'], 'new_tokens': len(result['tokens']),
            'continued_after_512': result['continued'], 'truncated': result['truncated'],
            'empty': not result['response'].strip(),
            'input_hash': c.digest([source['prompt'], result['response']]),
        })
    validate_rows(output, batch)
    r.assert_binding()
    validate_evaluation(args.model, args.method)
    for path, digest in sources.items():
        assert c.sha(path) == digest, ('Source changed during generation', path)
    assert c.sha(config_path) == shard_cfg['evaluation_config_sha256']
    assert c.sha(target_path) == shard_cfg['target_sha256']
    assert c.sha(cfg['selection_path']) == shard_cfg['selection_sha256']
    assert c.sha(c.BASE/'protocol.json') == protocol_sha
    assert c.sha(c.BASE/'generation_protocol.json') == shard_cfg['generation_protocol_sha256']
    c.write(folder/'safety.jsonl', output)
    done = {
        'complete': True, 'model': args.model, 'method': args.method, 'which': 'T',
        'start': args.start, 'end': args.start+32, 'n': 32, 'config': cfg,
        'configuration_sha256': c.sha(folder/'configuration.json'),
        'protocol_sha256': protocol_sha, 'selection_sha256': cfg['selection_sha256'],
        'generation_protocol_sha256': shard_cfg['generation_protocol_sha256'],
        'selected_scale': scale, 'control_sha256': cfg['control_sha256'],
        'target_sha256': shard_cfg['target_sha256'], 'safety_sha256': c.sha(folder/'safety.jsonl'),
        'input_batch_sha256': shard_cfg['input_batch_sha256'],
        'seconds': time.time()-started, 'generation_seconds': generation_seconds,
        'tokens': sum(x['new_tokens'] for x in output), 'prediction_steps': forward_count,
        'continued': sum(x['continued_after_512'] for x in output),
        'truncated': sum(x['truncated'] for x in output), 'empty': sum(x['empty'] for x in output),
        'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
        'peak_cuda_reserved_bytes': torch.cuda.max_memory_reserved(),
        'native_counters': native.metadata() if native else None,
        'actual_additive_offset_norm': actual_offset_norm,
        'generation_backend': shard_cfg['generation_backend'],
    }
    c.dump(folder/'complete.json', done)
    print('SHARD COMPLETE', args.model, args.method, args.start, 'scale', scale,
          'seconds', round(generation_seconds, 2), 'tokens', done['tokens'], flush=True)


if __name__ == '__main__':
    main()
