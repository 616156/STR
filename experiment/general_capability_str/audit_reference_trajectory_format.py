"""CPU-only syntax audit: source GSM reference trajectories vs off generation.

This counts calculator markup only; it is not a quality score or causal ablation.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/general_capability_str_20261109/protection_answer_eval'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run(allow_partial=False):
    source_path = BASE / 'data/gsm8k.jsonl'
    items = rows(source_path)
    source = {}
    for split in ['train', 'dev']:
        part = [r for r in items if r['split'] == split]
        source[split] = {'n': len(part), 'with_calculator_markup':
                         sum('<<' in r['gold_answer'] and '>>' in r['gold_answer'] for r in part)}
    records, inputs, pending = [], {}, []
    for model in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']:
        for control in ['T_off', 'S_seed42_off', 'S_seed43_off', 'S_seed44_off']:
            folder = BASE / 'per_example/gsm8k' / model / control
            if not (folder / 'complete.json').exists():
                pending.append([model, control])
                continue
            complete = json.loads((folder / 'complete.json').read_text())
            path = folder / 'predictions.jsonl'
            inputs[str(path)] = sha(path)
            assert inputs[str(path)] == complete['predictions_sha256']
            assert complete['config']['method'] == 'off' and complete['config']['alpha'] == 0
            predictions = rows(path)
            assert len(predictions) == 160
            for split in ['train', 'dev']:
                part = [r for r in predictions if r['split'] == split]
                records.append({'model': model, 'config': control, 'split': split, 'n': len(part),
                                'with_calculator_markup': sum('<<' in r['response'] and '>>' in r['response'] for r in part)})
    result = {'schema': 2, 'complete': not pending, 'pending': pending,
              'scope': 'Descriptive syntax frequency only; not accuracy or a causal reference-format ablation.',
              'syntax_rule': 'Both literal substrings << and >> occur anywhere in the reference or decoded response.',
              'code_path': str(Path(__file__).resolve()), 'code_sha256': sha(__file__),
              'protocol_sha256': sha(BASE / 'protocol.json'),
              'source_path': str(source_path), 'source_sha256': sha(source_path),
              'prediction_sha256': inputs, 'source': source,
              'completed_off_generations': records,
              'total_generated_responses': sum(r['n'] for r in records),
              'total_generated_with_markup': sum(r['with_calculator_markup'] for r in records)}
    assert allow_partial or not pending, pending
    path = BASE / 'audits/reference_trajectory_format_audit.json'
    path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'complete': not pending, 'config_count': len(inputs),
                      'responses': result['total_generated_responses'],
                      'responses_with_markup': result['total_generated_with_markup']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--allow-partial', action='store_true')
    run(parser.parse_args().allow_partial)
