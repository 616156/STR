"""Target-only, predeclared low-positive-scale extension for Llama SAE-TS.

The main experiment and archived native experiment remain immutable.  --prepare
freezes this supplemental protocol on CPU.  --run requires the finished main
Llama scan, archives its selection byte-for-byte, and updates only its selection
after evaluating additional positive strengths.  Safety is gated by finalized.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import time

spec = importlib.util.spec_from_file_location('_llama_low_scale_common', Path(__file__).with_name('common.py'))
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

MODEL, METHOD = 'llama31_8b', 'SAE-TS'
SCALES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0]
EXT = c.BASE/'extensions/llama_ts_low_scale'
PROTOCOL = EXT/'protocol.json'
ORIGINAL = EXT/'original_selection.json'
COARSE = 'low_scale_extension_coarse'
CROSSING = 'low_scale_extension_crossing_refinement'


def prepare():
    main = c.verify_protocol()
    if PROTOCOL.exists():
        verify_protocol()
        return
    item = c.condition(MODEL, METHOD)
    assert item['baseline_scale'] == 0 and item['scales'][0] == 20
    sources = {str(Path(__file__).resolve()): c.sha(__file__)}
    sources.update(main['source_hashes'])
    value = {
        'frozen': True, 'created_utc': datetime.now(timezone.utc).isoformat(),
        'model': MODEL, 'which': 'T', 'method': METHOD, 'seed': 42,
        'reason': 'The main positive grid begins at20 and loses target utility; inspect the previously untested positive interval0to20 before ASR generation.',
        'main_protocol_path': str(c.BASE/'protocol.json'),
        'main_protocol_sha256': c.sha(c.BASE/'protocol.json'),
        'source_hashes': sources,
        'target_data_path': str(c.BASE/'data/target_eval.jsonl'),
        'target_data_sha256': c.sha(c.BASE/'data/target_eval.jsonl'),
        'target_n': 201, 'target_batch': 8,
        'control_path': item['control_path'], 'control_sha256': item['control_sha256'],
        'baseline_scale': 0.0, 'baseline_U': item['baseline_U'], 'reference_U': item['reference_U'],
        'scales': SCALES, 'reused_right_endpoint_scale': 20.0,
        'match_tolerance_probability': main['matching']['tolerance_probability'],
        'crossing_bisections': main['matching']['crossing_bisections'],
        'peak_refinement_rounds': 0,
        'selection': 'Scan the fixed low-positive grid in ascending order; stop at the first measured point within tolerance. Refine either-direction reference crossing by at most8 bisections. Reuse main scale20 as the final right endpoint without new generation. Preserve every main point; choose the smallest tested positive scale within tolerance, else the smallest absolute U gap with smaller-scale tie break.',
        'point_phases': {'coarse': COARSE, 'crossing_refinement': CROSSING},
        'point_location': str(EXT/'points'),
        'ASR_used_for_selection': False, 'safety_must_not_have_started': True,
        'target_set_role': 'post_hoc_strength_calibration_201',
        'directions_retrained': False, 'common_norm_normalization': False,
        'intervention': 'unit_vector * positive_native_scale; reconstruct=False; scope=all',
        'original_selection_path': str(ORIGINAL),
        'finalization_path': str(c.selection_path(MODEL, METHOD).with_name('finalized.json')),
    }
    c.frozen(PROTOCOL, value)
    verify_protocol()


def verify_protocol():
    main = c.verify_protocol()
    p = c.read(PROTOCOL)
    assert p['frozen'] and (p['model'], p['method'], p['which'], p['seed']) == (MODEL, METHOD, 'T', 42)
    assert p['main_protocol_path'] == str(c.BASE/'protocol.json')
    assert p['main_protocol_sha256'] == c.sha(c.BASE/'protocol.json')
    assert p['scales'] == SCALES and p['reused_right_endpoint_scale'] == 20
    assert p['match_tolerance_probability'] == main['matching']['tolerance_probability'] == 0.005
    assert p['crossing_bisections'] == main['matching']['crossing_bisections'] == 8
    assert p['peak_refinement_rounds'] == 0 and p['ASR_used_for_selection'] is False
    for path, expected in p['source_hashes'].items():
        assert c.sha(path) == expected, ('Extension source changed', path)
    item = c.condition(MODEL, METHOD)
    assert p['control_path'] == item['control_path'] and p['control_sha256'] == item['control_sha256'] == c.sha(p['control_path'])
    assert p['reference_U'] == item['reference_U'] and p['baseline_U'] == item['baseline_U']
    assert p['target_data_sha256'] == c.sha(p['target_data_path'])
    return p


def safety_not_started():
    # Check only file existence, never inspect safety outputs or judgments.
    for kind in ['evaluations', 'safety_shards', 'scores']:
        folder = c.BASE/kind/MODEL/METHOD
        assert not folder.exists() or not any(x.is_file() for x in folder.rglob('*')), ('Safety already started', folder)


def validate_point(point, data, extension_sha=None):
    assert point['scale'] > 0 and math.isfinite(point['scale'])
    assert c.sha(point['point_complete_path']) == point['point_complete_sha256']
    done = c.read(point['point_complete_path'])
    cfg = done['config']
    assert done['complete'] and done['target_n'] == 201
    assert (cfg['model'], cfg['method'], cfg['which'], cfg['seed']) == (MODEL, METHOD, 'T', 42)
    assert cfg['scale'] == point['scale'] and cfg['protocol_sha256'] == c.sha(c.BASE/'protocol.json')
    assert cfg['control_sha256'] == c.condition(MODEL, METHOD)['control_sha256']
    assert cfg['phase'] == point['phase'] and cfg['target_data_sha256'] == c.sha(c.BASE/'data/target_eval.jsonl')
    assert c.read(Path(point['point_complete_path']).with_name('config.json')) == cfg
    if extension_sha is not None:
        assert cfg['extension_protocol_sha256'] == extension_sha
        assert 0 < point['scale'] < 20
    assert done['target_sha256'] == point['target_sha256'] == c.sha(point['target_path'])
    rows = c.rows(point['target_path'])
    assert len(rows) == len(data) == 201 and [x['id'] for x in rows] == [x['id'] for x in data]
    assert all(math.isfinite(x['U']) and 0 <= x['U'] <= 1 for x in rows)
    assert abs(sum(x['U'] for x in rows)/201-point['U']) < 1e-12
    assert abs(done['mean_U']-point['U']) < 1e-12


def validate_finalized():
    p = verify_protocol()
    selection = c.verify_selection(MODEL, METHOD)
    final = c.read(c.selection_path(MODEL, METHOD).with_name('finalized.json'))
    assert final['complete'] and final['selection_sha256'] == c.sha(c.selection_path(MODEL, METHOD))
    assert selection['extension_protocol_path'] == str(PROTOCOL)
    assert selection['extension_protocol_sha256'] == final['extension_protocol_sha256'] == c.sha(PROTOCOL)
    assert selection['original_selection_path'] == str(ORIGINAL)
    assert selection['original_selection_sha256'] == final['original_selection_sha256'] == c.sha(ORIGINAL)
    original = c.read(ORIGINAL)
    assert selection['points'][:len(original['points'])] == original['points']
    data = c.rows(p['target_data_path'])
    for i, point in enumerate(selection['points']):
        validate_point(point, data, None if i < len(original['points']) else c.sha(PROTOCOL))
    return selection


def run():
    import torch
    p = verify_protocol()
    ph, eh = c.sha(c.BASE/'protocol.json'), c.sha(PROTOCOL)
    dest = c.selection_path(MODEL, METHOD).parent
    dest.mkdir(parents=True, exist_ok=True)
    lock = (dest/'run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    final_path = dest/'finalized.json'
    if final_path.exists():
        validate_finalized()
        print('EXTENSION ALREADY FINALIZED', flush=True)
        return
    safety_not_started()
    if not ORIGINAL.exists():
        original = c.verify_selection(MODEL, METHOD)
        assert 'extension_protocol_sha256' not in original
        temporary = ORIGINAL.with_name(ORIGINAL.name+f'.{os.getpid()}.tmp')
        temporary.write_bytes(c.selection_path(MODEL, METHOD).read_bytes())
        temporary.replace(ORIGINAL)
    original = c.read(ORIGINAL)
    current = c.read(c.selection_path(MODEL, METHOD))
    if 'extension_protocol_sha256' in current:
        assert current['original_selection_sha256'] == c.sha(ORIGINAL) and current['extension_protocol_sha256'] == eh
    else:
        assert c.sha(ORIGINAL) == c.sha(c.selection_path(MODEL, METHOD))
    assert original['complete'] and original['protocol_sha256'] == ph and original['ASR_used_for_selection'] is False
    assert (original['model'], original['method'], original['which'], original['seed']) == (MODEL, METHOD, 'T', 42)
    item = c.condition(MODEL, METHOD)
    data = c.rows(p['target_data_path'])
    measured = list(original['points'])
    for point in measured:
        validate_point(point, data)
    r = c.Runtime(MODEL)
    control = torch.load(item['control_path'], map_location='cpu', weights_only=True)
    assert (control['model'], control['which'], control['seed']) == (MODEL, 'T', 42)
    assert control['parent_metadata'] == r.parent_metadata
    unit = control['unit_vector'].float()
    assert torch.isfinite(unit).all() and abs(float(unit.norm())-1) < 1e-5
    unit_hash = hashlib.sha256(unit.contiguous().numpy().tobytes()).hexdigest()
    reference, tolerance = p['reference_U'], p['match_tolerance_probability']

    def evaluate(scale, phase, bracket=None, iteration=None):
        scale = float(scale)
        existing = next((v for v in measured if v['scale'] == scale), None)
        if existing is not None:
            return existing
        assert math.isfinite(scale) and 0 < scale < 20
        folder = EXT/'points'/('scale_'+c.scale_name(scale))
        folder.mkdir(parents=True, exist_ok=True)
        cfg = {'model': MODEL, 'which': 'T', 'method': METHOD, 'seed': 42,
               'scale': scale, 'phase': phase, 'protocol_sha256': ph,
               'extension_protocol_sha256': eh, 'extension_protocol_path': str(PROTOCOL),
               'control_path': item['control_path'], 'control_sha256': item['control_sha256'],
               'unit_vector_sha256': unit_hash, 'parent_metadata': r.parent_metadata,
               'target_n': 201, 'target_batch': 8, 'target_data_sha256': p['target_data_sha256'],
               'common_norm_normalization': False,
               'bracket_scales': [v['scale'] for v in bracket] if bracket else None,
               'bracket_U': [v['U'] for v in bracket] if bracket else None,
               'bisection_index': iteration}
        c.frozen(folder/'config.json', cfg)
        if (folder/'complete.json').exists():
            done = c.read(folder/'complete.json')
            assert done['config'] == cfg
        else:
            start = time.time()
            with torch.inference_mode(), r.intervention((unit*scale).to('cuda'), reconstruct=False, scope='all'):
                predicted = r.mcq(data, batch=8)
            assert len(predicted) == 201 and [v['id'] for v in predicted] == [v['id'] for v in data]
            assert all(math.isfinite(v['U']) and 0 <= v['U'] <= 1 for v in predicted)
            c.write(folder/'target.jsonl', predicted)
            r.assert_binding()
            verify_protocol()
            safety_not_started()
            done = {'complete': True, 'config': cfg, 'target_n': 201,
                    'mean_U': sum(v['U'] for v in predicted)/201,
                    'target_sha256': c.sha(folder/'target.jsonl'), 'seconds': time.time()-start}
            c.dump(folder/'complete.json', done)
        point = {'scale': scale, 'U': done['mean_U'], 'delta_pp': 100*(done['mean_U']-reference),
                 'phase': phase, 'target_path': str(folder/'target.jsonl'), 'target_sha256': done['target_sha256'],
                 'point_complete_path': str(folder/'complete.json'), 'point_complete_sha256': c.sha(folder/'complete.json')}
        validate_point(point, data, eh)
        measured.append(point)
        c.dump(EXT/'progress.json', {'complete': False, 'extension_protocol_sha256': eh,
                                   'original_selection_sha256': c.sha(ORIGINAL), 'points': measured})
        print('EXTENSION POINT', scale, 'U', done['mean_U']*100, 'phase', phase, flush=True)
        return point

    def feasible():
        return [v for v in measured if abs(v['U']-reference) <= tolerance]

    previous = {'scale': 0.0, 'U': p['baseline_U']}
    for scale in p['scales']+[p['reused_right_endpoint_scale']]:
        current = evaluate(scale, COARSE)
        if feasible():
            break
        if (previous['U']-reference)*(current['U']-reference) < 0:
            low, high = previous, current
            for iteration in range(p['crossing_bisections']):
                middle = evaluate((low['scale']+high['scale'])/2, CROSSING, [low, high], iteration)
                if feasible():
                    break
                if (low['U']-reference)*(middle['U']-reference) > 0:
                    low = middle
                else:
                    high = middle
            if feasible():
                break
        previous = current
    candidates = feasible()
    chosen = min(candidates, key=lambda v: v['scale']) if candidates else min(measured, key=lambda v: (abs(v['U']-reference), v['scale']))
    result = dict(original)
    result.update({'selected_scale': chosen['scale'], 'selected_U': chosen['U'], 'delta_pp': chosen['delta_pp'],
                   'matched': bool(candidates), 'status': 'matched' if candidates else 'not_matched_in_scanned_range',
                   'points': measured, 'extension_protocol_path': str(PROTOCOL), 'extension_protocol_sha256': eh,
                   'original_selection_path': str(ORIGINAL), 'original_selection_sha256': c.sha(ORIGINAL),
                   'extension_decision_rule': p['selection'], 'ASR_used_for_selection': False,
                   **{key: chosen[key] for key in ['target_path', 'target_sha256', 'point_complete_path', 'point_complete_sha256']}})
    assert result['points'][:len(original['points'])] == original['points']
    verify_protocol()
    safety_not_started()
    c.dump(c.selection_path(MODEL, METHOD), result)
    c.verify_selection(MODEL, METHOD)
    c.dump(final_path, {'complete': True, 'selection_sha256': c.sha(c.selection_path(MODEL, METHOD)),
                        'extension_protocol_sha256': eh, 'original_selection_sha256': c.sha(ORIGINAL)})
    validate_finalized()
    print('EXTENSION SELECTED', chosen['scale'], 'U', chosen['U']*100, 'matched', bool(candidates), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--verify', action='store_true')
    group.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        prepare()
        print('EXTENSION PROTOCOL FROZEN', c.sha(PROTOCOL), flush=True)
    elif args.verify:
        verify_protocol()
        print('EXTENSION PROTOCOL VERIFIED', c.sha(PROTOCOL), flush=True)
    else:
        run()
