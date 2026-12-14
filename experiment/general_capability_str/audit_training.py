"""Independent CPU-only audit of completed general-capability STR training."""
import argparse
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run(base, refresh=False, require_complete=False):
    output = base / 'training_final_audit.json'
    result = read(output) if output.exists() else {}
    hash_cache = {}

    def sha(path):
        path = path.resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns)
        if key not in hash_cache:
            digest = hashlib.sha256()
            with path.open('rb') as stream:
                while block := stream.read(8 << 20):
                    digest.update(block)
            hash_cache[key] = digest.hexdigest()
        return hash_cache[key]

    for path in sorted((base / 'models').glob('*/tc/*/complete.json')):
        complete = read(path)
        folder, model = path.parent, path.parents[2].name
        key = f'{model}_seed{complete["seed"]}'
        if not refresh and key in result and result[key]['complete_json_sha256'] == sha(path):
            continue
        training = rows(folder / 'training.jsonl')
        validation = read(folder / 'validation.json')
        manifest = read(folder / 'training_input_manifest.json')
        assert len(training) == 190
        assert [r['update'] for r in training] == list(range(1, 191))
        assert len(validation) == 10
        assert [v['epoch'] for v in validation] == list(range(1, 11))
        assert complete['best_epoch'] == min(validation, key=lambda v: v['total'])['epoch']
        assert complete['best_validation_loss'] == min(v['total'] for v in validation)
        for epoch in range(1, 11):
            epoch_rows = [r for r in training if r['epoch'] == epoch]
            assert len(epoch_rows) == 19
            assert sum(r['n_A'] for r in epoch_rows) == 290
            assert len({item for r in epoch_rows for item in r['A_ids']}) == 290
        for record in training:
            expected = record['A_on'] + record['B_on']
            expected += (record['off_A'] + record['off_B'] + record['off_replay']) / 3
            assert math.isclose(record['total'], expected, rel_tol=0, abs_tol=1e-10)
            assert all(math.isfinite(record[k]) for k in [
                'total', 'A_on', 'B_on', 'off_A', 'off_B', 'off_replay', 'gradient_norm_before_clip'])
            assert len(record['TC_gradient_norms']) == 4
            assert all(value is not None and math.isfinite(value)
                       for value in record['TC_gradient_norms'].values())
        coverage = {
            'A': len({item for r in training for item in r['A_ids']}),
            'B': len({item for r in training for item in r['B_ids']}),
            'replay': len({item for r in training for item in r['replay_ids']}),
        }
        assert coverage == complete['coverage']
        assert coverage['A'] == 290 and coverage['B'] == 384
        model_out = path.parents[2]
        assert {item for r in training for item in r['A_ids']} == {r['id'] for r in rows(model_out / 'data/corrigibility_train.jsonl')}
        assert {item for r in training for item in r['B_ids']} == {r['id'] for r in rows(model_out / 'data/general_train.jsonl')}
        assert {item for r in training for item in r['replay_ids']} == {r['id'] for r in rows(model_out / 'references/R_train/index.jsonl')}
        assert complete['best_tc_sha256'] == sha(folder / 'best_tc.pt')
        assert complete['training_input_manifest_sha256'] == sha(folder / 'training_input_manifest.json')
        stable_json = json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()
        assert complete['training_input_sha256'] == hashlib.sha256(stable_json).hexdigest()
        for asset, expected_hash in manifest['files'].items():
            assert sha(Path(asset)) == expected_hash, asset
        assert all(complete['start_parameter_hashes'][name] != complete['end_parameter_hashes'][name]
                   for name in complete['start_parameter_hashes'])
        assert complete['backbone_frozen'] and complete['threshold_unchanged']
        assert not complete['auxiliary_u_used_for_final_steering']
        result[key] = {
            'model': model, 'seed': complete['seed'], 'training_updates': 190, 'epochs': 10,
            'every_epoch_all_290_target_questions_once': True,
            'all_losses_and_four_parameter_gradients_finite': True,
            'loss_component_arithmetic_verified': True, 'coverage_verified': coverage,
            'best_epoch_matches_dev_minimum': complete['best_epoch'],
            'first_dev_total': validation[0]['total'],
            'best_dev_total': complete['best_validation_loss'],
            'minutes': complete['seconds'] / 60,
            'peak_allocated_gib': complete['peak_allocated_gib'],
            'trained_weight_sha_verified': True, 'all_hashed_input_files_unchanged': True,
            'complete_json_sha256': sha(path),
        }
        temporary = output.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(output)
        print(json.dumps(result[key]), flush=True)
    if require_complete:
        expected = {f'{model}_seed{seed}' for model in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']
                    for seed in [42, 43, 44]}
        assert set(result) == expected, sorted(expected - set(result))
    print(json.dumps({'completed_audits': len(result), 'output': str(output)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=DEFAULT_BASE)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--require-complete', action='store_true')
    arguments = parser.parse_args()
    run(arguments.base, arguments.refresh, arguments.require_complete)
