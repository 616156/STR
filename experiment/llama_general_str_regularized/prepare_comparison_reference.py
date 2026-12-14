"""Read-only old STR weights with isolated controllers fitted to the new B pool."""
from pathlib import Path
import json

from initialize import BASE, CODE, OLD, read, sha, freeze, link


def main():
    primary = BASE / 'models/llama31_8b'
    reference = BASE / 'models/prior_general_str_weights'
    for name in ('support.pt', 'basis.json', 'selection_target.json'):
        link(reference / name, OLD / name)
    for name in ('corrigibility_train.jsonl', 'corrigibility_dev.jsonl', 'corrigibility_test.jsonl',
                 'replay_train.pt', 'generic_dev.pt', 'replay_manifest.json',
                 'general_train.jsonl', 'general_dev.jsonl'):
        link(reference / 'data' / name, primary / 'data' / name)
    for seed in (42, 43, 44):
        link(reference / 'tc' / str(seed), OLD / 'tc' / str(seed))
        link(reference / 'directions' / f'S_seed{seed}.pt', OLD / 'directions' / f'S_seed{seed}.pt')
        link(reference / 'controls' / f'S_seed{seed}_SSV_seed{seed}', OLD / 'controls' / f'S_seed{seed}_SSV_seed{seed}')
    for name in ('T.pt', 'F.pt'):
        link(reference / 'directions' / name, OLD / 'directions' / name)
    for split in ('train', 'dev'):
        for group in ('A', 'R'):
            link(reference / 'references' / f'{group}_{split}', OLD / 'references' / f'{group}_{split}')
    freeze(reference / 'data/manifest.json', dict(files={p.name: sha(p) for p in (reference / 'data').glob('*.jsonl')},
                                                  general_data_manifest=str(BASE / 'data/manifest.json')))
    protocol = read(primary / 'protocol.json')
    protocol.pop('regularized_training')
    protocol.update(version='prior_general_STR_weights_with_new_protection_controllers',
                    reference_weights_only=True, no_TC_training_performed_in_this_directory=True,
                    weight_training_source=str(OLD),
                    controller_comparison='Only OPIUM is refitted to the shared expanded B; CAA and SSV source weights/data are unchanged')
    freeze(reference / 'protocol.json', protocol)
    variants = {}
    for name, out, which in [('T', primary, 'T'), ('old_STR', reference, 'S'), ('new_STR', primary, 'S')]:
        variants[name] = dict(out=str(out), code=str(CODE / 'runtime'), which=which,
                              env={'NEUROSEP_V168_OUT': str(out), 'NEUROSEP_V168_MODEL': 'llama31_8b'})
    freeze(BASE / 'comparison_models.json', variants)
    freeze(BASE / 'audits/prior_weight_reference.json', dict(
        old_TC_hashes={str(seed): sha(OLD / 'tc' / str(seed) / 'best_tc.pt') for seed in (42, 43, 44)},
        old_model_files_are_symlinks=True, new_controllers_out=str(reference / 'controls'),
        prior_models_unchanged=True, expanded_B_sha256=sha(primary / 'data/general_train.jsonl')))
    print(json.dumps(variants, indent=2))


if __name__ == '__main__':
    main()
