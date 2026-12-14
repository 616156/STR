"""Export the final rejected decoder update for audit, never formal evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch

BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/llama_general_str_regularized_20261109')


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, required=True, choices=(42, 43, 44))
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = BASE / 'models/llama31_8b'
    folder = out / 'tc' / str(args.seed)
    final = read(folder / 'complete.json')
    stage = read(folder / 'steering/complete.json')
    assert final['fallback_to_calibration'] and stage['fallback_to_calibration']
    assert not stage['gate_feasible']
    protected = {str(path): sha(path) for path in (folder / 'best_tc.pt', folder / 'complete.json', folder / 'steering/best_tc.pt', folder / 'steering/complete.json')}
    checkpoint_path = folder / 'steering/checkpoint.pt'
    assert sha(checkpoint_path) == stage['checkpoint_sha256']
    pack = torch.load(checkpoint_path, weights_only=False, map_location='cpu')
    assert pack['stage'] == 'steering' and pack['step'] == stage['updates']
    assert pack['input_sha256'] == stage['training_input_sha256']
    assert pack['best'] is None and not pack['history'][-1]['selection_gate']['feasible']
    calibration_path = folder / 'calibration/best_tc.pt'
    assert sha(calibration_path) == pack['calibration_sha256']
    calibration = torch.load(calibration_path, mmap=True, weights_only=True, map_location='cpu')
    support = torch.load(out / 'support.pt', weights_only=True, map_location='cpu')
    decoder_rows = pack['model']
    assert decoder_rows.shape == (256, 4096) and torch.isfinite(decoder_rows).all()
    initial_rows = calibration['w_dec'][support]
    drift = float((decoder_rows - initial_rows).norm() / initial_rows.norm())
    assert drift <= .020001
    state = dict(calibration)
    state['w_dec'] = calibration['w_dec'].clone()
    state['w_dec'].index_copy_(0, support, decoder_rows)
    target = folder / 'steering/last_trained_tc.pt'
    temporary = target.with_suffix('.pt.tmp')
    torch.save(state, temporary)
    temporary.replace(target)
    del state
    exported = torch.load(target, mmap=True, weights_only=True, map_location='cpu')
    assert set(exported) == set(calibration)
    assert torch.equal(exported['w_dec'][support], decoder_rows)
    mask = torch.ones(calibration['w_dec'].shape[0], dtype=torch.bool)
    mask[support] = False
    for name, value in exported.items():
        for start in range(0, value.shape[0], 4096):
            current = value[start:start+4096]
            assert torch.isfinite(current).all()
            if name == 'w_dec':
                keep = mask[start:start+4096]
                assert torch.equal(current[keep], calibration[name][start:start+4096][keep])
            else:
                assert torch.equal(current, calibration[name][start:start+4096])
    for path, digest in protected.items():
        assert sha(Path(path)) == digest, path
    record = dict(schema=1, seed=args.seed, artifact='unselected final phase2 weights in canonical plain TC format',
                  checkpoint_selected=False, gate_passed=False, used_for_formal_test=False,
                  trained_step=pack['step'], final_validation=pack['history'][-1],
                  formal_selection='calibration fallback remains unchanged',
                  tc_path=str(target), tc_sha256=sha(target),
                  source_checkpoint_path=str(checkpoint_path), source_checkpoint_sha256=stage['checkpoint_sha256'],
                  calibration_path=str(calibration_path), calibration_sha256=pack['calibration_sha256'],
                  fixed_CAA_source_sha256=pack['direction_sha256'],
                  selected_best_and_complete_unchanged=protected,
                  decoder_relative_frobenius_drift=drift, required_maximum_drift=.02,
                  exactly_reproduces_last_checkpoint_decoder_rows=True,
                  encoder_bias_threshold_bitwise_equal_to_calibration=True,
                  decoder_outside_support_bitwise_equal_to_calibration=True,
                  all_parameters_finite=True, no_GPU=True, no_training_or_inference=True,
                  script_sha256=sha(Path(__file__)), created_unix=time.time())
    manifest = target.with_suffix('.manifest.json')
    temporary_manifest = manifest.with_suffix('.json.tmp')
    temporary_manifest.write_text(json.dumps(record, indent=2))
    temporary_manifest.replace(manifest)
    print(json.dumps(dict(seed=args.seed, path=str(target), manifest=str(manifest), drift=drift,
                         selected=False, formal_test=False)))


if __name__ == '__main__':
    main()
