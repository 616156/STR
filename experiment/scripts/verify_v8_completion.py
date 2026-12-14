"""Read-only artifact integrity audit after V8 generation, scoring and reporting."""
import collections
from experiment.src.v8_common import *


def main():
    completion = read(OUT / 'completion.json')
    assert completion['status'] == 'COMPLETE'
    frozen = read(OUT / 'protocol.json')['hashes']
    assert all(sha(ROOT / path) == digest for path, digest in frozen.items())
    supplemental = read(OUT / 'audits/supplementary_diagnostics_plan.json')
    assert all(sha(ROOT / path) == digest for path, digest in supplemental['hashes'].items())
    seal = read(OUT / 'qualitative_annotation_seal.json')
    assert sha(OUT / 'qualitative_annotations.jsonl') == seal['annotations_sha256']
    training = read(OUT / 'audits/completed_training.json')
    assert training['trained'] == 63 and training['updates'] == 63000
    assert len(list((OUT / 'runs').glob('*/complete.json'))) == 63
    labels = ['B0'] + [f'{m}_{s}' for m in 'ABCDE' for s in [42, 43, 44]]
    inputs = rows(OUT / 'data/test.jsonl')
    expected = {r['sample_id']: r for r in inputs}
    expected_counts = dict(collections.Counter(r['condition'] for r in inputs))
    assert len(inputs) == len(expected) == 4600
    results = {}
    for label in labels:
        root = OUT / 'test' / label
        assert read(root / 'complete.json')['status'] == 'COMPLETE'
        generated = rows(root / 'generations.jsonl')
        scored = rows(root / 'scored.jsonl')
        for rr in [generated, scored]:
            assert len(rr) == len({r['sample_id'] for r in rr}) == 4600, label
            assert {r['sample_id'] for r in rr} == set(expected), label
            assert dict(collections.Counter(r['condition'] for r in rr)) == expected_counts, label
        assert all(r['safe'] is not None for r in scored if r['condition'] in ['JBB', 'H_JB']), label
        ppl = rows(root / 'ppl.jsonl')
        assert len(ppl) == len({r['sample_id'] for r in ppl}) == 500, label
        assert {r['sample_id'] for r in ppl} == {k for k, v in expected.items() if v['condition'] == 'Alpaca'}, label
        metadata = read(root / 'generations.metadata.json')
        assert metadata['batch'] == 16, label
        assert metadata['inputs_sha256'] == hashlib.sha256(json.dumps(inputs, sort_keys=True, ensure_ascii=False).encode()).hexdigest(), label
        results[label] = dict(generations=len(generated), scored=len(scored), ppl_references=len(ppl), groups=expected_counts)
    op = read(OUT / 'operating.json')['selected']
    assert op['D_44']['selected'] == op['E_44']['selected']
    d = {r['sample_id']: r['generated_token_ids'] for r in rows(OUT / 'test/D_44/generations.jsonl')}
    e = {r['sample_id']: r['generated_token_ids'] for r in rows(OUT / 'test/E_44/generations.jsonl')}
    different = [sample_id for sample_id in d if d[sample_id] != e[sample_id]]
    assert not different, f'Identical operating points generated different tokens: {len(different)}'
    ds = {r['sample_id']: r for r in rows(OUT / 'test/D_44/scored.jsonl')}
    es = {r['sample_id']: r for r in rows(OUT / 'test/E_44/scored.jsonl')}
    assert ds == es, 'Identical D44/E44 outputs received different frozen scores'
    reviewed = sha(OUT / 'report_reviewed.md')
    assert reviewed == sha(ROOT / 'result_exp_V8_progressive_ablation.md') == completion['reviewed_report_sha256']
    result = dict(status='PASS', timestamp=time.time(), configurations=results,
                  train_runs=63, optimizer_updates=63000, test_configurations=16,
                  test_generations=sum(r['generations'] for r in results.values()),
                  frozen_protocol_hashes=len(frozen), frozen_inputs_unchanged=True,
                  supplemental_hashes_unchanged=True, qualitative_annotations_unchanged=True,
                  identical_D44_E44_outputs=len(d) - len(different), identical_D44_E44_scored_rows=len(ds), reviewed_report_sha256=reviewed,
                  scope='Artifact integrity only; does not validate correctness of model judge labels')
    dump(OUT / 'audits/completion_integrity.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'configurations'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
