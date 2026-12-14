"""Initialize the isolated Llama capability calibration and regularization run."""
from pathlib import Path
import hashlib
import json

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT / 'experiment/llama_general_str_regularized'
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
PRIOR = ROOT / 'experiment/outputs/general_capability_str_20261109'
OLD = PRIOR / 'models/llama31_8b'
RUNTIME_SOURCE = ROOT / 'experiment/general_capability_str/runtime/cross_model'


def read(p):
    return json.loads(p.read_text())


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def freeze(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        assert read(p) == value, p
    else:
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def link(p, target):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() or p.is_symlink():
        assert p.resolve() == target.resolve(), p
    else:
        p.symlink_to(target.resolve(), target_is_directory=target.is_dir())


def main():
    spec = read(CODE / 'training_spec.json')
    assert spec['alpha'] == 2 and spec['seeds'] == [42, 43, 44]
    assert spec['gate']['mmlu_n'] == spec['gate']['gsm8k_n'] == 64
    data = read(BASE / 'data/manifest.json')
    runtime = CODE / 'runtime'
    runtime.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for p in RUNTIME_SOURCE.glob('*.py'):
        q = runtime / p.name
        if q.exists():
            assert q.read_bytes() == p.read_bytes(), q
        else:
            q.write_bytes(p.read_bytes())
        provenance[str(q)] = {'source': str(p), 'sha256': sha(p)}
    out = BASE / 'models/llama31_8b'
    for name in ('support.pt', 'basis.json', 'selection_target.json'):
        link(out / name, OLD / name)
    for name in ('corrigibility_train.jsonl', 'corrigibility_dev.jsonl', 'corrigibility_test.jsonl',
                 'replay_train.pt', 'generic_dev.pt', 'replay_manifest.json'):
        link(out / 'data' / name, OLD / 'data' / name)
    for split in ('train', 'dev'):
        link(out / 'data' / f'general_{split}.jsonl', BASE / 'data' / f'protection_{split}.jsonl')
        for group in ('A', 'R'):
            link(out / 'references' / f'{group}_{split}', OLD / 'references' / f'{group}_{split}')
    for name in ('T.pt', 'F.pt'):
        link(out / 'directions' / name, OLD / 'directions' / name)
    for seed in spec['seeds']:
        link(out / 'controls' / f'T_SSV_seed{seed}', OLD / 'controls' / f'T_SSV_seed{seed}')
    freeze(out / 'data/manifest.json', dict(files={p.name: sha(p) for p in (out / 'data').glob('*.jsonl')},
                                            general_data_manifest=str(BASE / 'data/manifest.json')))
    prior_protocol = read(OLD / 'protocol.json')
    keep = ['model_key', 'model_spec', 'replay_batch', 'replay_tokens', 'chat_date',
            'TC_native_precision', 'support_fixed_from_F']
    protocol = {k: prior_protocol[k] for k in keep}
    protocol.update(version='llama_general_str_regularized_20261109', protection_target='general capability',
                    deployment_alphas=[2], seeds=spec['seeds'], B_train=1536, B_dev=384,
                    regularized_training=spec, controls_trained_at_alpha=1,
                    TC_training_strengths=[2], TC_validation_strengths=[0, 2],
                    main_comparison='Original, prior STR weights and newly calibrated/regularized STR at alpha2 and off; same frozen test inputs',
                    general_reference='T-off own greedy continuations up to2048 with true EOS; up to128 deterministic response positions, full-vocabulary KL; source answers are not prefixes',
                    checkpoint_selection='Protection-dev actual answers plus target-dev gates, followed by validation loss; no test-driven checkpoint selection',
                    interpretation='Combined training/data intervention; not a single-factor sample-size or overfitting ablation',
                    original_protocol=str(OLD / 'protocol.json'), original_protocol_sha256=sha(OLD / 'protocol.json'),
                    protection_data_manifest_sha256=sha(BASE / 'data/manifest.json'))
    freeze(out / 'protocol.json', protocol)
    freeze(out / 'training_spec.json', spec)
    models = {'llama31_8b': dict(out=str(out), code=str(runtime),
                                env={'NEUROSEP_V168_OUT': str(out), 'NEUROSEP_V168_MODEL': 'llama31_8b'},
                                original_source=read(PRIOR / 'models.json')['llama31_8b']['original_source'],
                                prior_general_source=str(OLD))}
    freeze(BASE / 'models.json', models)
    freeze(BASE / 'runtime_provenance.json', provenance)
    freeze(BASE / 'initialization.json', dict(training_spec_sha256=sha(CODE / 'training_spec.json'),
                                             data_manifest_sha256=sha(BASE / 'data/manifest.json'),
                                             protocol_sha256=sha(out / 'protocol.json'),
                                             copied_runtime_files=len(provenance),
                                             source_weights_read_only=True))
    print(json.dumps(models, indent=2))


if __name__ == '__main__':
    main()
