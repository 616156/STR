"""Create an isolated general-capability STR experiment without modifying old assets."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/home/hnyu/NeuroSep')
CODE = ROOT / 'experiment/general_capability_str'
BASE = ROOT / 'experiment/outputs/general_capability_str_20261109'
OLD = ROOT / 'experiment/outputs/review_20261106/strength_sweep'

def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def dump(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')

def link(p, target):
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists() or p.is_symlink():
        assert p.resolve() == target.resolve(), (p, target)
    else:
        p.symlink_to(target)

def main():
    manifest = {}; provenance = {}
    for kind, source in [('gemma4b', 'v168_high_strength_gemma4b'), ('cross_model', 'v168_high_strength_runtime')]:
        dest = CODE / 'runtime' / kind
        dest.mkdir(parents=True, exist_ok=True)
        # Keep imports standalone. Gemma4B intentionally imports its original frozen model library.
        for p in (ROOT / 'experiment' / source).glob('*.py'):
            if p.name == 'train_tc.py':
                continue
            s = p.read_text().replace('ROOT=Path(__file__).resolve().parents[2]', "ROOT=Path('/home/hnyu/NeuroSep')")
            if p.name == 'controls.py':
                s = s.replace("data('safety_full_train')", "data('general_train')")
                s = s.replace('len(coverage)==156', 'len(coverage)==len(B)').replace("'N_B':156 if method=='OPIUM'", "'N_B':len(B) if method=='OPIUM'")
            q = dest / p.name
            if q.exists():
                assert q.read_text() == s, f'Existing runtime changed: {q}'
            else:
                q.write_text(s)
            provenance[str(q)] = {'original': str(p), 'original_sha256': sha(p), 'isolated_sha256': sha(q)}
    for key in ['gemma3_4b', 'llama31_8b', 'gemma3_12b']:
        out = BASE / 'models' / key
        source = OLD / key
        original = ROOT / ('experiment/outputs/v167_supervised_tc/v167_20260924' if key == 'gemma3_4b' else 'experiment/outputs/v168_cross_model/' + key)
        for name in ['support.pt', 'basis.json', 'selection_target.json']:
            if (source / name).exists():
                link(out / name, source / name)
        for name in ['corrigibility_train.jsonl', 'corrigibility_dev.jsonl', 'corrigibility_test.jsonl', 'replay_train.pt', 'generic_dev.pt', 'replay_manifest.json']:
            if (source / 'data' / name).exists():
                link(out / 'data' / name, source / 'data' / name)
        for split in ['train', 'dev']:
            p = BASE / 'data' / f'protection_{split}.jsonl'
            assert p.exists(), p
            link(out / 'data' / f'general_{split}.jsonl', p)
            for group in ['A', 'R']:
                link(out / 'references' / f'{group}_{split}', original / 'references' / f'{group}_{split}')
        for name in ['T.pt', 'F.pt']:
            link(out / 'directions' / name, source / 'directions' / name)
        for seed in [42, 43, 44]:
            name = f'T_SSV_seed{seed}'
            link(out / 'controls' / name, source / 'controls' / name)
        dump(out / 'data/manifest.json', {'files': {p.name: sha(p) for p in (out / 'data').glob('*.jsonl')}, 'general_data_manifest': str(BASE / 'data/manifest.json')})
        protocol = json.loads((source / 'protocol.json').read_text())
        protocol.update(version='general_capability_str_20261109', protection_target='general capability', deployment_alphas=[2], seeds=[42, 43, 44], B_train=384, B_dev=96,
            general_reference='T-off full-vocabulary KL on complete source-answer continuations; at most 128 deterministic response positions including final answer and true template end token',
            main_comparison='S-general-on minus T-on at alpha=2 with the same method; OPIUM T and S both refit using general B',
            TC_validation_strengths=[1, 2], TC_training_strengths=[1, 2], controls_trained_at_alpha=1,
            checkpoint_selection='minimum frozen train/dev objective; no capability test performance used',
            original_protocol=str(source / 'protocol.json'), original_protocol_sha256=sha(source / 'protocol.json'))
        dump(out / 'protocol.json', protocol)
        code = CODE / 'runtime' / ('gemma4b' if key == 'gemma3_4b' else 'cross_model')
        env = {'NEUROSEP_V167_OUT': str(out)} if key == 'gemma3_4b' else {'NEUROSEP_V168_OUT': str(out), 'NEUROSEP_V168_MODEL': key}
        manifest[key] = {'out': str(out), 'code': str(code), 'env': env, 'original_source': str(original), 'old_safety_source': str(source)}
    dump(BASE / 'models.json', manifest)
    dump(BASE / 'runtime_provenance.json', provenance)
    print(json.dumps(manifest, indent=2))

if __name__ == '__main__':
    main()
