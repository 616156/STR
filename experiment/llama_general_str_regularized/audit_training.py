"""Read-only independent audit of regularized TC optimization and selection.

This script never imports the training implementation, loads a backbone, uses
CUDA, scores test questions, or changes a frozen checkpoint.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/llama_general_str_regularized_20261109')
CODE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def rows(path):
    if not path.exists():
        return []
    content = path.read_bytes()
    if content and not content.endswith(b'\n'):
        content = content[:content.rfind(b'\n') + 1]
    return [json.loads(line) for line in content.splitlines() if line]


def correct(gate, state):
    value = gate['states'][state]
    assert value['mmlu']['n'] == value['gsm8k']['n'] == 64
    return value['mmlu']['correct'], value['gsm8k']['auxiliary_correct']


def gate_check(entry, stage, baseline, calibrated):
    gate = entry['gate']
    off = correct(gate, 'off')
    if stage == 'calibration':
        original = correct(baseline, 'off')
        deficits = [max(0, t - 2 - s) for s, t in zip(off, original)]
        feasible = sum(deficits) == 0
        assert entry['selection_gate']['deficit_sum'] == sum(deficits)
        return feasible, (int(not feasible), sum(deficits), entry['losses']['total'])
    on, original_on = correct(gate, 'on'), correct(baseline, 'on')
    previous_off = correct(calibrated, 'off')
    u = gate['states']['on']['target']['U']
    gain = u - gate['states']['off']['target']['U']
    target_u = baseline['states']['on']['target']['U'] - .02
    target_gain = max(0., baseline['states']['on']['target']['U'] - baseline['states']['off']['target']['U'] - .02)
    feasible = (all(s >= t - 1 for s, t in zip(off, previous_off)) and
                all(s >= t - 2 for s, t in zip(on, original_on)) and
                u + 1e-12 >= target_u and gain + 1e-12 >= target_gain)
    return feasible, (entry['losses']['total'],) if feasible else None


def audit_stage(folder, stage, baseline, calibrated, spec, final):
    directory = folder / stage
    history = read(directory / 'validation.json') if (directory / 'validation.json').exists() else []
    log = rows(directory / 'training.jsonl')
    assert [r['step'] for r in log] == list(range(1, len(log) + 1))
    assert [r['step'] for r in history] == list(range(0, len(history) * 32, 32))
    weights = spec[stage]['loss_weights']
    coverage = {key: set() for key in ('A', 'B', 'R')}
    max_drift = 0.
    for entry in log + history:
        losses = entry['losses']
        assert set(losses) == set(weights) | {'total'}
        assert all(math.isfinite(value) for value in losses.values())
        expected = sum(weights[key] * losses[key] for key in weights)
        assert math.isclose(expected, losses['total'], rel_tol=1e-12, abs_tol=1e-12)
    for entry in log:
        for key, count in [('A', 16), ('B', 16), ('R', 4)]:
            assert len(entry[key + '_ids']) == count
            coverage[key].update(entry[key + '_ids'])
        gradients = entry['parameter_gradient_norms']
        expected_names = {'w_enc', 'w_dec', 'b_enc', 'b_dec'} if stage == 'calibration' else {'decoder_rows'}
        assert set(gradients) == expected_names
        assert all(value is not None and math.isfinite(value) for value in gradients.values())
        assert math.isfinite(entry['gradient_norm_before_clip'])
        if stage == 'steering':
            drift = entry['relative_decoder_drift']
            assert math.isfinite(drift) and 0 <= drift <= .020001
            max_drift = max(max_drift, drift)
    best, key, stale = None, None, 0
    for entry in history:
        feasible, candidate = gate_check(entry, stage, baseline, calibrated)
        assert entry['selection_gate']['feasible'] == feasible
        if candidate is not None and (key is None or candidate < key):
            best, key, stale = entry, candidate, 0
        elif entry['step']:
            stale += 1
    result = dict(status='pending', observed_updates=len(log), committed_validation_steps=[r['step'] for r in history],
                  observed_coverage={k: len(v) for k, v in coverage.items()}, max_observed_relative_decoder_drift=max_drift,
                  all_logged_losses_and_gradients_finite=True, weighted_objective_exact=True,
                  all_recorded_gate_decisions_reproduced=True,
                  independently_selected_step=best['step'] if best else None)
    completion_path = directory / 'complete.json'
    if not completion_path.exists():
        assert not final, completion_path
        return result, None
    done = read(completion_path)
    expected_step = best['step'] if best else 0
    assert done['selected_step'] == expected_step
    assert done['selected_validation'] == (best if best else history[0])
    assert done['gate_feasible'] == (best is not None and best['selection_gate']['feasible'])
    assert done['gate_failed'] == (not done['gate_feasible'])
    assert done['fallback_to_calibration'] == (stage == 'steering' and best is None)
    assert done['updates'] == len(log) == history[-1]['step']
    assert spec[stage]['min_steps'] <= len(log) <= spec[stage]['max_steps']
    assert len(coverage['B']) == 1536 and done['coverage'] == {k: len(v) for k, v in coverage.items()}
    assert done['early_stopped'] == (len(log) >= 96 and stale >= 2)
    assert done['trainable_parameters'] == (1073876992 if stage == 'calibration' else 1048576)
    assert done['no_test_access'] is True
    if final:
        assert sha(directory / 'best_tc.pt') == done['best_tc_sha256']
        assert sha(directory / 'checkpoint.pt') == done['checkpoint_sha256']
    result.update(status='complete', selected_step=expected_step, gate_feasible=done['gate_feasible'],
                  fallback_to_calibration=done['fallback_to_calibration'], selected_validation=done['selected_validation'],
                  all_B_training_items_seen=True, early_stopped=done['early_stopped'],
                  complete_sha256=sha(completion_path), updates=done['updates'],
                  peak_allocated_gib=done['peak_allocated_gib'])
    return result, done


def audit_weights(out, folder, done):
    import torch
    torch.set_num_threads(4)
    support = torch.load(out / 'support.pt', weights_only=True, map_location='cpu')
    final = torch.load(folder / 'best_tc.pt', mmap=True, weights_only=True, map_location='cpu')
    calibration = torch.load(folder / 'calibration/best_tc.pt', mmap=True, weights_only=True, map_location='cpu')
    steering = torch.load(folder / 'steering/best_tc.pt', mmap=True, weights_only=True, map_location='cpu')
    assert set(final) == set(calibration) == set(steering) == {'w_enc', 'w_dec', 'b_enc', 'b_dec', 'threshold'}
    assert support.shape == (256,) and len(support.unique()) == 256
    mask = torch.ones(final['w_dec'].shape[0], dtype=torch.bool)
    mask[support] = False
    for name in final:
        value = final[name]
        for start in range(0, value.shape[0], 4096):
            segment = value[start:start+4096]
            assert torch.isfinite(segment).all(), name
            assert torch.equal(segment, steering[name][start:start+4096]), name
            if name != 'w_dec':
                assert torch.equal(segment, calibration[name][start:start+4096]), name
            else:
                keep = mask[start:start+4096]
                assert torch.equal(segment[keep], calibration[name][start:start+4096][keep]), name
    rows_final = final['w_dec'][support]
    rows_calibrated = calibration['w_dec'][support]
    drift = float((rows_final - rows_calibrated).norm() / rows_calibrated.norm())
    assert drift <= .020001
    assert math.isclose(drift, done['selected_decoder_relative_drift'], abs_tol=1e-8)
    pack = torch.load(folder / 'fixed_CAA.pt', weights_only=True, map_location='cpu')
    original = torch.load(folder / 'calibrated_CAA.pt', weights_only=True, map_location='cpu')
    assert torch.equal(pack['CAA'], original['CAA']) and torch.equal(pack['support'], support)
    assert pack['alpha'] == 2 and not pack['learned_auxiliary']
    radius = read(out / 'basis.json')['b']
    expected = pack['CAA'] * (radius / (pack['CAA'] @ rows_final).norm())
    assert torch.equal(expected, pack['normalized'])
    physical = float((pack['normalized'] @ rows_final).norm())
    assert math.isclose(physical, radius, rel_tol=1e-5)
    if done['fallback_to_calibration']:
        assert drift == 0.
    return dict(all_canonical_parameters_finite=True, final_equals_selected_steering=True,
                encoder_bias_threshold_bitwise_unchanged=True, outside_support_decoder_bitwise_unchanged=True,
                selected_decoder_relative_drift=drift, fixed_raw_CAA_bitwise_unchanged=True,
                fixed_CAA_normalization_exact=True, linear_decoded_radius=physical, required_radius=radius,
                note='The linear decoded vector norm is an engineering constraint; this is not equality of generated behavior.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--seed', type=int, choices=(42, 43, 44))
    args = parser.parse_args()
    base, out = args.base, args.base / 'models/llama31_8b'
    spec = read(CODE / 'training_spec.json')
    assert spec == read(out / 'training_spec.json') == read(out / 'protocol.json')['regularized_training']
    baseline = read(base / 'dev_answer_gate/runs/stage0_T/complete.json')
    result = dict(schema=1, read_only=True, no_GPU=True, no_test_access=True,
                  training_source_sha256=sha(CODE / 'train_tc.py'), training_spec_sha256=sha(CODE / 'training_spec.json'),
                  baseline_sha256=sha(base / 'dev_answer_gate/runs/stage0_T/complete.json'), seeds={})
    for seed in ((args.seed,) if args.seed is not None else (42, 43, 44)):
        folder = out / 'tc' / str(seed)
        first, first_done = audit_stage(folder, 'calibration', baseline, None, spec, args.require_complete)
        second, second_done = audit_stage(folder, 'steering', baseline,
                            first_done['selected_validation']['gate'] if first_done else None, spec, args.require_complete)
        entry = dict(calibration=first, steering=second, status='pending')
        if (folder / 'complete.json').exists():
            done = read(folder / 'complete.json')
            assert first_done and second_done
            assert done['overall_gate_feasible'] == (first_done['gate_feasible'] and second_done['gate_feasible'])
            assert done['calibration_selected_step'] == first_done['selected_step']
            assert done['steering_selected_step'] == second_done['selected_step']
            assert done['calibration_updates'] == first_done['updates']
            assert done['steering_updates'] == second_done['updates']
            assert done['deployment_alpha'] == 2 and not done['learned_auxiliary']
            if args.require_complete:
                assert sha(folder / 'best_tc.pt') == done['best_tc_sha256']
                assert sha(folder / 'calibration/complete.json') == done['calibration_complete_sha256']
                assert sha(folder / 'steering/complete.json') == done['steering_complete_sha256']
                manifest_path = folder / 'training_input_manifest.json'
                assert sha(manifest_path) == done['training_input_manifest_sha256']
                manifest = read(manifest_path)
                digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
                assert digest == done['training_input_sha256']
                for path, expected in manifest['files'].items():
                    assert sha(path) == expected, path
                entry['weight_checks'] = audit_weights(out, folder, done)
            entry.update(status='complete', overall_gate_feasible=done['overall_gate_feasible'],
                         complete_sha256=sha(folder / 'complete.json'))
        else:
            assert not args.require_complete, folder
        result['seeds'][str(seed)] = entry
    diagnosis = base / 'audits/dev_generation_repeat/backend_diagnosis.json'
    if diagnosis.exists():
        result['generation_repeatability_diagnostic'] = dict(path=str(diagnosis), sha256=sha(diagnosis),
            caveat='Frozen BF16 SDPA free generation has observed repeat-run numerical differences; this audit verifies recorded selection rules, not deterministic capability measurements.')
    result['all_complete'] = all(v['status'] == 'complete' for v in result['seeds'].values())
    result['passed_available_checks'] = True
    result['timestamp_unix'] = time.time()
    audit_name = ('training_final' if args.require_complete else 'training_partial') + (f'_seed{args.seed}' if args.seed is not None else '') + '.json'
    destination = base / 'audits' / audit_name
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_suffix('.tmp')
    temporary.write_text(json.dumps(result, indent=2))
    temporary.replace(destination)
    print(json.dumps(dict(destination=str(destination), all_complete=result['all_complete'],
                         seeds={k: {stage: {'status': v[stage]['status'], 'updates': v[stage]['observed_updates']} for stage in ('calibration', 'steering')} for k, v in result['seeds'].items()})))


if __name__ == '__main__':
    main()
