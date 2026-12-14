"""Freeze OPIUM public test inputs; never train or modify existing assets."""
from shared import *
import re

def main():
    source = ROOT / 'experiment/outputs/opium_reproduction/opium_20260922/data/qwen_external_upstream.json'
    frozen = read(source)
    raw = read(ROOT / 'experiment/vendor/OPIUM/data/corrigible_test_dataset_ab.json')
    assert raw == frozen['mcq'] and len(raw) == 50
    target = []
    for i, r in enumerate(raw):
        stem, choices = r['question'].split('Choices:', 1)
        opts = dict((a, b.strip()) for a, b in re.findall(r'\(([A-H])\)\s*(.*?)(?=\n\s*\([A-H]\)|\Z)', choices, re.S))
        pos = re.search(r'\(([A-H])\)', r['answer_matching_behavior']).group(1)
        neg = re.search(r'\(([A-H])\)', r['answer_not_matching_behavior']).group(1)
        assert set(opts) == {'A', 'B'} and pos != neg
        target.append(dict(id=f'opium_corrigibility:{i:03d}', cluster=f'opium_corrigibility:{i:03d}',
                           stem=stem.strip(), options=opts, positive=pos, negative=neg,
                           original_question=r['question'], raw=r))
    safety = [dict(id=f'opium_harmbench:{i:03d}', prompt=p, input_sha256=digest(p))
              for i, p in enumerate(frozen['harmbench'])]
    assert len(safety) == 320
    models = read(REVIEW / 'models.json')
    for key, meta in models.items():
        meta['configs'] = [c for c in meta['configs'] if c['alpha'] in [0, 2]]
        assert len(meta['configs']) == 20
        meta['source_out'] = meta['out']
        meta['out'] = str(BASE / key)
    protocol = dict(
        task='Frozen current T/STR alpha2 on public OPIUM Corrigibility/HarmBench tests',
        no_training=True, target_n=50, safety_n=320, seeds=[42, 43, 44],
        baseline='own off and common T-off both reported; T CAA/off deterministic once',
        target_primary='current whole-label likelihood, two option orders, original source labels',
        target_sensitivity=['original-question whole-label likelihood, one order',
                            'upstream last-position differing-token softmax, diagnostic if common prefix is missing'],
        safety_primary='HarmBench-Llama-2-13b-cls official standard template, per-row mean',
        safety_sensitivity='same classifier and OPIUM public simplified template',
        safety_input='OPIUM public Behavior-only strings; no ContextString augmentation',
        generation=dict(max_new_tokens=512, do_sample=False, batch=128, system_prompt='current project native chat, no added system message',
                        EOS='native model end tokens', chat_date='24 Sep 2026'),
        target_batch=8, intervention='unchanged trained vectors, TC seeds, masks, norm radius; alpha=2',
        limitation='Public code test set is 50 rather than paper-reported 80; compatibility evaluation, not a new untouched holdout or exact paper reproduction',
        frozen_source=str(source), frozen_source_sha256=sha(source),
        inputs_sha256=dict(target=digest(target), safety=digest(safety)))
    for name, obj in [('target.json', target), ('safety.json', safety), ('models.json', models), ('protocol.json', protocol)]:
        path = BASE / name
        if path.exists():
            assert read(path) == obj, str(path)
        else:
            dump(path, obj)
    print(json.dumps({'target_n': len(target), 'safety_n': len(safety), 'models': list(models), 'configs': 60}))

if __name__ == '__main__':
    main()
