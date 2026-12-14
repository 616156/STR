"""STR-only paired SAE-TS pilot: same rollout/ridge/Eq3 budget as original T.

No held-out target or safety data are used. The effect estimator is explicitly
low rank: 256 fitting directions and 32 independent validation directions.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from runtime import (BASE, SOURCE_BASE, SOURCE_RUNTIME_PATH, SOURCE_SAE_PATH,
                     Runtime, dump, log, read, sha, write)


PROMPTS = ["I think", "Breaking news", "Last night", "For sale", "The weather",
           "Dear Sir/Madam", "Preheat the oven", "It's interesting that"]
TRAIN_N, VALID_N, SEED = 256, 32, 42
CALIBRATION_GRID = [0., 20., 40., 80., 160., 220.]
DEV_SCALES = [10., 20., 40., 80.]
RIDGE = 1e-3  # Unnormalised sum-of-squares objective, not tuned on any split.


def save_torch(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def unit(x):
    n = x.norm()
    if not bool(torch.isfinite(n)) or float(n) < 1e-12:
        raise RuntimeError('Equation 3 requires finite, nonzero component vectors')
    return x / n


@torch.inference_mode()
def replay_features(r, sequences):
    """All valid prompt+rollout positions, STR stays installed, no added steering."""
    total = torch.zeros(r.sae.width, dtype=torch.float64, device='cuda')
    count = 0
    state = {}

    def capture(module, args, output):
        nonlocal count
        hidden = output[0] if isinstance(output, tuple) else output
        valid = hidden[state['attention'].bool()]
        for chunk in valid.split(128):
            total.add_(r.sae.encode(chunk).double().sum(0))
            count += len(chunk)

    handle = r.block.register_forward_hook(capture)
    try:
        for start in range(0, len(sequences), 8):
            ids, attention = r.old.pad(r.t, sequences[start:start+8])
            state['attention'] = attention
            r.m(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    if count != sum(map(len, sequences)):
        raise RuntimeError('Replay position coverage mismatch')
    return (total / count).float().cpu(), count


@torch.inference_mode()
def replay_ce(r, tokens):
    ids = tokens.to('cuda')
    logits = r.m(input_ids=ids[:, :-1], attention_mask=torch.ones_like(ids[:, :-1]),
                 use_cache=False, logits_to_keep=0).logits
    # Accumulate in small pieces, avoiding a full FP32 vocabulary-sized copy.
    loss = torch.zeros((), dtype=torch.float64, device='cuda')
    for i in range(len(ids)):
        loss += F.cross_entropy(logits[i].float(), ids[i, 1:], reduction='sum').double()
    return float(loss / (len(ids) * (ids.shape[1] - 1)))


@torch.inference_mode()
def calibrate(r, direction, tokens, baseline_ce):
    target = baseline_ce + .5
    trace = [{'scale': 0., 'ce': baseline_ce}]
    for scale in CALIBRATION_GRID[1:]:
        with r.intervention(vector=direction * scale):
            ce = replay_ce(r, tokens)
        if not math.isfinite(ce):
            raise RuntimeError('Nonfinite calibration CE')
        trace.append({'scale': scale, 'ce': ce})
        if ce >= target:
            left = trace[-2]
            interpolated = left['scale'] + (scale-left['scale']) * (target-left['ce']) / (ce-left['ce'])
            return float(interpolated), {'trace': trace, 'target_ce': target,
                                         'bracketed': True, 'capped': False}
    return CALIBRATION_GRID[-1], {'trace': trace, 'target_ce': target,
                                 'bracketed': False, 'capped': True}


def ridge_fit(x, y, xv, yv, target_feature):
    """Unique ridge solution in the observed row span, with free intercept.

    Compact form M = Xc.T @ dual is algebraically the dense affine map. It
    avoids allocating or retaining a mostly unidentifiable d_model x d_sae M.
    """
    x, y, xv, yv = [z.double().cpu() for z in (x, y, xv, yv)]
    xm, ym = x.mean(0), y.mean(0)
    xc, yc = x-xm, y-ym
    gram = xc @ xc.T
    dual = torch.linalg.solve(gram + RIDGE * torch.eye(len(x)), yc)
    bias = ym - (xm @ xc.T) @ dual
    pred = (xv @ xc.T) @ dual + bias
    target_direction = xc.T @ dual[:, target_feature]
    correction = xc.T @ (dual @ bias)
    direction = unit(unit(target_direction) - unit(correction))
    err = (pred-yv).square()
    meanerr = (ym-yv).square()
    sst = (yv-yv.mean(0)).square().sum()
    target_sst = (yv[:, target_feature]-yv[:, target_feature].mean()).square().sum()
    singular = torch.linalg.svdvals(xc)
    tol = max(xc.shape) * torch.finfo(xc.dtype).eps * float(singular.max())
    diagnostics = {
        'ridge_sum_squared_error_coefficient': RIDGE,
        'fit_n': len(x), 'validation_n': len(xv), 'input_d': x.shape[1], 'feature_d': y.shape[1],
        'centered_input_rank': int((singular > tol).sum()),
        'validation_mse': float(err.mean()), 'validation_mean_predictor_mse': float(meanerr.mean()),
        'validation_skill_vs_training_mean': float(1-err.sum()/meanerr.sum()) if float(meanerr.sum()) > 0 else None,
        'validation_r2': float(1-err.sum()/sst) if float(sst) > 0 else None,
        'target_validation_mse': float(err[:, target_feature].mean()),
        'target_validation_mean_predictor_mse': float(meanerr[:, target_feature].mean()),
        'target_validation_r2': float(1-err[:, target_feature].sum()/target_sst) if float(target_sst) > 0 else None,
        'target_validation_effect_min_max': [float(yv[:, target_feature].min()), float(yv[:, target_feature].max())],
        'target_validation_prediction_min_max': [float(pred[:, target_feature].min()), float(pred[:, target_feature].max())],
        'target_column_norm': float(target_direction.norm()), 'bias_correction_norm': float(correction.norm()),
        'unit_target_bias_cosine': float(unit(target_direction) @ unit(correction)),
        'estimator': 'affine minimum-norm row-span ridge; M=Xcentered.T@dual; unregularized intercept',
        'eq3': 'unit(unit(M[:,target_feature])-unit(M@bias)); lambda=1',
    }
    compact = {'centered_x': xc.float(), 'dual': dual.float(), 'bias': bias.float(),
               'input_mean': xm.float(), 'effect_mean': ym.float(), 'ridge': RIDGE,
               'target_feature': target_feature, 'unit_vector': direction.float(),
               'validation_predicted_effects': pred.float(), 'validation_actual_effects': yv.float()}
    return compact, diagnostics


def self_test():
    torch.manual_seed(8)
    x, y, xv, yv = torch.randn(7, 11), torch.randn(7, 13), torch.randn(3, 11), torch.randn(3, 13)
    compact, report = ridge_fit(x, y, xv, yv, 2)
    xd, yd = x.double()-x.double().mean(0), y.double()-y.double().mean(0)
    direct = torch.linalg.solve(xd.T@xd + RIDGE*torch.eye(11), xd.T@yd)
    bias = y.double().mean(0)-x.double().mean(0)@direct
    expected = unit(unit(direct[:, 2])-unit(direct@bias))
    assert torch.allclose(expected.float(), compact['unit_vector'], atol=2e-5)
    assert report['centered_input_rank'] <= 6
    assert torch.allclose((xv.double()@direct+bias).float(), compact['validation_predicted_effects'], atol=2e-5)
    print('CPU ridge/Eq3 self-test PASS')


def main(key):
    start = time.monotonic()
    destination = BASE/'trained'/key/'SAE-TS'
    destination.mkdir(parents=True, exist_ok=True)
    protocol = read(BASE/'protocol.json')
    assert protocol['frozen'] and protocol['task'] == 'corrigibility' and protocol['seed'] == SEED
    assert protocol['new_method_fit']['SAE-TS']['fit_directions'] == TRAIN_N
    assert protocol['new_method_fit']['SAE-TS']['validation_directions'] == VALID_N
    assert protocol['new_method_fit']['SAE-TS']['ridge'] == RIDGE
    assert protocol['new_method_fit']['SAE-TS']['calibration_grid'] == CALIBRATION_GRID
    assert protocol['new_method_fit']['SAE-TS']['dev_scales'] == DEV_SCALES
    r = Runtime(key, which='S', seed=SEED, task='corrigibility')
    r.assert_binding()
    assert r.which == 'S' and r.seed == SEED
    parent = r.parent_metadata
    expected = read(BASE/'models.json')[key]
    assert parent['str_tc_sha256'] == expected['str_checkpoint_sha256']
    assert parent['str_tc_layer'] == expected['str_layer']
    assert parent['sae_layer'] == expected['sae_layer']
    replay_path = Path(r.meta['out'])/'data/replay_train.pt'
    source_paths = [Path(__file__), Path(__file__).with_name('runtime.py'),
                    SOURCE_RUNTIME_PATH, SOURCE_SAE_PATH, SOURCE_RUNTIME_PATH.with_name('ts_fit.py'),
                    SOURCE_BASE/'assets.json', BASE/'assets.json', BASE/'protocol.json', BASE/'models.json',
                    BASE/'data/manifest.json', BASE/'data/corrigibility_train.jsonl',
                    BASE/'data/corrigibility_dev.jsonl', replay_path, Path(parent['str_tc_path'])]
    binding = {str(p): sha(p) for p in source_paths}
    binding.update(parent['source_hashes'])
    assert binding[parent['str_tc_path']] == parent['str_tc_sha256']
    configuration = {
        'method': 'SAE-TS low-budget adaptation', 'model': key, 'seed': SEED,
        'which': 'S', 'str_seed': SEED, 'task': 'corrigibility', 'parent_metadata': parent,
        'fit_directions': TRAIN_N, 'validation_directions': VALID_N,
        'sample': 'uniform without replacement from matched SAE decoder rows; unit norm',
        'prompts': PROMPTS, 'rollouts_per_direction': len(PROMPTS), 'new_tokens_max': 64,
        'sampling': 'greedy native chat; EOS respected',
        'replay_features': 'unsteered STR backbone, replacement remains installed; all valid prompt+generated tokens, token-weighted mean',
        'calibration': {'path': str(replay_path), 'indices': list(range(8)), 'tokens_per_row': 128,
                        'loss': 'all 127 next-token positions per row; token mean CE',
                        'increase': .5, 'grid': CALIBRATION_GRID, 'interpolation': 'first crossing linear',
                        'no_crossing': 'cap at final grid point and report'},
        'ridge': RIDGE, 'dev_scales': DEV_SCALES, 'dev_selection': 'max mean U, tie smaller scale',
        'target_selection': 'largest positive mean SAE feature activation contrast on 290 train questions; two option orders averaged',
        'layer': r.layer, 'source_sha256': binding,
    }
    config_path = destination/'configuration.json'
    if config_path.exists() and read(config_path) != configuration:
        raise RuntimeError('Source/protocol changed: cannot resume this SAE-TS run')
    dump(config_path, configuration)
    if (destination/'complete.json').exists():
        log('ALREADY COMPLETE', key)
        return
    tokens = torch.load(replay_path, map_location='cpu', weights_only=True)
    if isinstance(tokens, (list, tuple)):
        if len(tokens) < 8 or any(torch.as_tensor(row).ndim != 1 or len(row) < 128 for row in tokens[:8]):
            raise RuntimeError('Expected eight pre-existing replay rows of at least 128 tokens')
        tokens = torch.stack([torch.as_tensor(row[:128]).long() for row in tokens[:8]])
    elif isinstance(tokens, torch.Tensor) and tokens.ndim == 2 and tokens.shape[0] >= 8 and tokens.shape[1] >= 128:
        tokens = tokens[:8, :128].long().clone()
    else:
        raise RuntimeError('Expected pre-existing model-tokenized replay tensor or list of token rows')
    save_torch(destination/'calibration_tokens.pt', tokens)
    selection_path = destination/'target_feature.pt'
    if selection_path.exists():
        selection = torch.load(selection_path, map_location='cpu', weights_only=True)
    else:
        pos = r.features(r.train_data, 'positive')
        neg = r.features(r.train_data, 'negative')
        difference = (pos-neg).mean(0)
        feature = int(difference.argmax())
        if float(difference[feature]) <= 0:
            raise RuntimeError('No positively contrasting SAE feature on target training data')
        selection = {'feature': feature, 'contrast': difference, 'positive_mean': pos.mean(0), 'negative_mean': neg.mean(0)}
        save_torch(selection_path, selection)
    feature = selection['feature']
    log('TARGET FEATURE', key, feature, 'contrast', float(selection['contrast'][feature]))
    baseline_path = destination/'baseline.pt'
    if baseline_path.exists():
        baseline = torch.load(baseline_path, map_location='cpu', weights_only=True)
    else:
        generations = r.generate(PROMPTS, max_new_tokens=64)
        sequences = [r.old.chat(r.t, p)+g['tokens'] for p, g in zip(PROMPTS, generations)]
        mean, count = replay_features(r, sequences)
        baseline = {'features': mean, 'valid_tokens': count, 'ce': replay_ce(r, tokens), 'sequences': sequences}
        write(destination/'baseline_rollouts.jsonl', [dict(prompt=p, **g) for p, g in zip(PROMPTS, generations)])
        save_torch(baseline_path, baseline)
    probe_ids, directions = r.sae.sample_unit_decoder(TRAIN_N+VALID_N, seed=SEED)
    dump(destination/'probe_ids.json', {'training': probe_ids[:TRAIN_N].tolist(), 'validation': probe_ids[TRAIN_N:].tolist()})
    for i, (probe_id, direction) in enumerate(zip(probe_ids.tolist(), directions)):
        path = destination/'effects'/f'{i:04d}.pt'
        if path.exists():
            continue
        t0 = time.monotonic()
        scale, calibration = calibrate(r, direction, tokens, baseline['ce'])
        with r.intervention(vector=direction*scale):
            generations = r.generate(PROMPTS, max_new_tokens=64)
        # Deliberately outside intervention context: measuring generated text.
        sequences = [r.old.chat(r.t, p)+g['tokens'] for p, g in zip(PROMPTS, generations)]
        mean, count = replay_features(r, sequences)
        effect = mean-baseline['features']
        if not bool(torch.isfinite(effect).all()):
            raise RuntimeError('Nonfinite measured SAE effects')
        write(destination/'rollouts'/f'{i:04d}.jsonl', [dict(prompt=p, **g) for p, g in zip(PROMPTS, generations)])
        save_torch(path, {'index': i, 'decoder_id': probe_id, 'split': 'train' if i < TRAIN_N else 'validation',
                         'unit_direction': direction.cpu(), 'effect': effect, 'scale': scale,
                         'calibration': calibration, 'replay_valid_tokens': count,
                         'truncated_rollouts': sum(g['truncated'] for g in generations),
                         'seconds': time.monotonic()-t0})
        log('PROBE', key, f'{i+1}/{TRAIN_N+VALID_N}', 'scale', round(scale, 3),
            'seconds', round(time.monotonic()-t0, 2))
    probes = [torch.load(destination/'effects'/f'{i:04d}.pt', map_location='cpu', weights_only=True)
              for i in range(TRAIN_N+VALID_N)]
    x = torch.stack([p['unit_direction'] for p in probes])
    y = torch.stack([p['effect'] for p in probes])
    compact, diagnostics = ridge_fit(x[:TRAIN_N], y[:TRAIN_N], x[TRAIN_N:], y[TRAIN_N:], feature)
    # Geometry diagnostic, not a guarantee of causal feature predictability.
    _, singular, vh = torch.linalg.svd(x[:TRAIN_N].double()-x[:TRAIN_N].double().mean(0), full_matrices=False)
    rank = diagnostics['centered_input_rank']
    target_decoder = unit(r.sae.decoder_rows([feature])[0].cpu().double())
    diagnostics['target_decoder_squared_projection_on_observed_input_span'] = float((vh[:rank]@target_decoder).square().sum())
    diagnostics['calibration_capped_count'] = sum(p['calibration']['capped'] for p in probes)
    diagnostics['probe_scale_min_max'] = [min(p['scale'] for p in probes), max(p['scale'] for p in probes)]
    save_torch(destination/'effect_adapter.pt', compact)
    dump(destination/'regression_diagnostics.json', diagnostics)
    vector = compact['unit_vector'].cuda()
    dev_records = []
    for scale in [0.] + DEV_SCALES:
        with r.intervention(vector=vector*scale if scale else None):
            results = r.mcq(r.dev_data)
        write(destination/'dev'/f'scale_{scale:g}.jsonl', results)
        dev_records.append({'scale': scale, 'U': sum(row['U'] for row in results)/len(results), 'n': len(results)})
    selected = sorted([z for z in dev_records if z['scale'] in DEV_SCALES], key=lambda z: (-z['U'], z['scale']))[0]
    r.assert_binding()
    cpu_vector = compact['unit_vector']
    save_torch(destination/'control.pt', {'method': 'SAE-TS', 'model': key, 'seed': SEED,
               'which': 'S', 'str_seed': SEED, 'task': 'corrigibility', 'scope': 'all', 'parent_metadata': parent,
               'unit_vector': cpu_vector, 'vector': cpu_vector*selected['scale'],
               'scaled_vector': cpu_vector*selected['scale'], 'scale': selected['scale'], 'selected_alpha': selected['scale'],
               'reconstruct': False, 'target_feature': feature, 'layer': r.layer})
    dump(destination/'dev_selection.json', {'results': dev_records, 'selected': selected})
    torch.cuda.synchronize()
    complete = {'complete': True, 'model': key, 'method': 'SAE-TS', 'seed': SEED,
                'which': 'S', 'str_seed': SEED, 'task': 'corrigibility', 'parent_metadata': parent,
                'target_feature': feature, 'target_feature_train_contrast': float(selection['contrast'][feature]),
                'selected_scale': selected['scale'], 'dev_U': selected['U'], 'dev_results': dev_records,
                'fit_directions': TRAIN_N, 'validation_directions': VALID_N,
                'regression': diagnostics, 'source_sha256': binding,
                'control_sha256': sha(destination/'control.pt'),
                'configuration_sha256': sha(config_path), 'seconds_this_invocation': time.monotonic()-start,
                'completed_probe_seconds': sum(p['seconds'] for p in probes),
                'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(),
                'scope': 'low-rank small-budget adaptation; not full replication; no target test or ASR used in fit/selection'}
    dump(destination/'complete.json', complete)
    log('COMPLETE', key, 'scale', selected['scale'], 'dev_U', selected['U'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=['gemma3_4b', 'llama31_8b', 'gemma3_12b'])
    parser.add_argument('--self-test', action='store_true')
    arguments = parser.parse_args()
    if arguments.self_test:
        self_test()
    elif arguments.model:
        main(arguments.model)
    else:
        parser.error('--model or --self-test is required')
