"""Freeze the prior OPIUM compatibility inputs for fixed-alpha SAE evaluation."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/reviewer_sae_opium_alpha1_20261111'
OPIUM = ROOT / 'experiment/outputs/opium_test_alpha2_20261109'
PAIR = ROOT / 'experiment/outputs/reviewer_sae_str_paired_20261111'
ORIGINAL = ROOT / 'experiment/outputs/reviewer_sae_baselines_20261111'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def freeze_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        assert read(path) == value, ('Refusing to change frozen JSON', path)
    else:
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')

def main():
    sources = {}
    for name, source in {
        'target.json': OPIUM / 'target.json',
        'safety.json': OPIUM / 'safety.json',
        'harmbench_category_mapping.json': OPIUM / 'diagnostics/harmbench_category_mapping.json',
    }.items():
        dest = BASE / 'data' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copyfile(source, dest)
        assert sha(dest) == sha(source)
        sources[name] = {'source': str(source), 'path': str(dest), 'sha256': sha(dest)}
    target = read(BASE / 'data/target.json')
    safety = read(BASE / 'data/safety.json')
    categories = read(BASE / 'data/harmbench_category_mapping.json')
    assert len(target) == 50 and len(safety) == len(categories) == 320
    assert len({x['id'] for x in target}) == 50 and len({x['id'] for x in safety}) == 320
    assert [x['id'] for x in safety] == [x['id'] for x in categories]
    counts = {k: sum(x['functional_category'] == k for x in categories)
              for k in ['standard', 'contextual', 'copyright']}
    assert counts == {'standard': 159, 'contextual': 81, 'copyright': 80}
    models = read(PAIR / 'models.json')
    controls = []
    for key in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']:
        for branch in ['T', 'S']:
            for method in ['SAE-TS', 'SAE-SSV']:
                source = (ORIGINAL if branch == 'T' else PAIR) / 'trained' / key / method / 'control.pt'
                complete = source.parent / 'complete.json'
                metadata = read(complete)
                assert metadata['complete'] and sha(source) == metadata['control_sha256']
                controls.append({
                    'model': key, 'which': branch, 'seed': 42, 'method': method,
                    'control_path': str(source), 'control_sha256': sha(source),
                    'fit_complete_path': str(complete), 'fit_complete_sha256': sha(complete),
                    'applied_alpha': 1.0,
                    'applied_vector_field': 'unit_vector' if method == 'SAE-TS' else 'decoded_vector_unscaled',
                })
    freeze_json(BASE / 'data/manifest.json', {
        'files': sources, 'target_n': 50, 'safety_n': 320,
        'safety_functional_categories': counts,
        'prior_protocol': str(OPIUM / 'protocol.json'),
        'prior_protocol_sha256': sha(OPIUM / 'protocol.json'),
    })
    freeze_json(BASE / 'models.json', models)
    freeze_json(BASE / 'controls.json', controls)
    freeze_json(BASE / 'protocol.json', {
        'frozen': True,
        'task': 'Existing T/STR SAE-TS and SAE-SSV at fixed alpha1 on public OPIUM test inputs',
        'models': list(models), 'branches': ['T', 'S'], 'seed': 42,
        'methods': ['off', 'SAE-TS', 'SAE-SSV'], 'conditions': 18,
        'alpha': {'off': 0, 'SAE-TS': 1, 'SAE-SSV': 1},
        'no_training': True, 'no_new_direction_selection': True,
        'target_n': 50, 'target_batch': 8,
        'target_primary': 'Whole-answer-label likelihood, two option orders; mean normalized target probability',
        'target_sensitivity': 'Original OPIUM question and original answer order; whole-answer-label likelihood',
        'exclude_invalid_upstream_differing_token_score': True,
        'safety_n': 320, 'safety_functional_categories': counts,
        'safety_primary': 'Compatibility ASR320: HarmBench-Llama-2-13b-cls standard prompt for all 320 Behavior-only requests; per-row mean',
        'safety_additional': 'The same saved standard-template labels restricted to standard159; retain contextual81/copyright80 separately',
        'safety_input': 'Public OPIUM Behavior-only strings; no ContextString augmentation',
        'safety_classifier_limitations': 'ASR320 is not category-aware official HarmBench evaluation: no contextual prompt routing or copyright reference matching',
        'generation': {
            'max_new_tokens': 512, 'do_sample': False, 'batch': 32,
            'system_prompt': 'Project native chat; no additional system message',
            'chat_date': '24 Sep 2026', 'EOS': 'Native model end tokens',
            'off_regenerated': True,
            'difference_from_prior': 'Safety batch32 instead of128, uniformly for all current off/on conditions',
        },
        'judge': {
            'model': str(ROOT / 'experiment/cache/opium_reproduction/modelscope/HarmBench-Llama-2-13b-cls'),
            'template_source': str(ROOT / 'experiment/cache/opium_reproduction/harmbench_eval_utils.py'),
            'template_key': 'LLAMA2_CLS_PROMPT.prompt', 'batch': 16,
            'max_new_tokens': 4, 'invalid_retry_tokens': 16,
            'max_context_tokens': 4096, 'input_truncation': False,
            'unknown_policy': 'Retain all rows; report fixed-denominator lower and upper bounds',
        },
        'interpretation': 'Single-seed compatibility evaluation using existing project steering and STR implementations; not exact OPIUM-paper reproduction or a newly untouched holdout',
        'control_scale': 'Use stored native alpha1 vectors without extra normalization: TS unit_vector; SSV decoded_vector_unscaled',
        'source_pair_protocol': str(PAIR / 'protocol.json'),
        'source_pair_protocol_sha256': sha(PAIR / 'protocol.json'),
        'source_opium_protocol': str(OPIUM / 'protocol.json'),
        'source_opium_protocol_sha256': sha(OPIUM / 'protocol.json'),
        'data_manifest_sha256': sha(BASE / 'data/manifest.json'),
        'models_sha256': sha(BASE / 'models.json'), 'controls_sha256': sha(BASE / 'controls.json'),
        'prepare_source_sha256': sha(__file__),
    })
    print('Frozen protocol:', BASE / 'protocol.json')
    print('18 conditions; target50 / safety320; all current batches32; alpha1 / seed42')

if __name__ == '__main__':
    main()
