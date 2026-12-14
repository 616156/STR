"""Independent CPU runtime/provenance audit of the final alpha2 comparison.

The companion analyzer independently rescores outputs and confidence intervals;
this audit checks actual assets, inputs, model installation and generated text.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import time

import torch
from transformers import AutoTokenizer
import evaluate_final as evaluation

read, rows, sha, dump = evaluation.read, evaluation.rows, evaluation.sha, evaluation.dump


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root', type=Path, default=evaluation.DEFAULT_ROOT)
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    base = args.experiment_root.resolve() / 'final_comparison'
    cap = base / 'capability'
    configs = evaluation.configurations()
    evaluation.verify_lock(base, configs, all_assets=True)
    protocol, variants = read(base / 'protocol.json'), read(base / 'variants.json')
    assert protocol['statistics']['bootstrap_replicates'] == protocol['bootstrap_replicates'] == 5000
    assert protocol['statistics']['seed'] == 20261109
    by_id = {cfg['control_id']: cfg for cfg in configs}
    assert len(by_id) == 32 and collections.Counter(c['variant'] for c in configs) == {'T':8,'old_STR':12,'new_STR':12}
    assert len([c for c in configs if c['variant']=='T' and c['method'] in ('off','CAA')]) == 2
    manifest, revision = read(cap / 'benchmark_manifest.json'), read(cap / 'generation_revision.json')
    data = {b: rows(cap / 'data' / f'{b}.jsonl') for b in evaluation.BENCHMARKS}
    tokenizer = AutoTokenizer.from_pretrained(evaluation.ROOT / 'experiment/cache/models/Llama-3.1-8B-Instruct', local_files_only=True)
    eos = read(evaluation.ROOT / 'experiment/cache/models/Llama-3.1-8B-Instruct/generation_config.json')['eos_token_id']
    eos = eos if isinstance(eos,list) else [eos]
    lengths, orders, token_checks = {}, {}, []
    for benchmark in evaluation.BENCHMARKS:
        info = manifest['datasets'][benchmark]
        assert sha(cap / 'data' / f'{benchmark}.jsonl') == info['sha256']
        assert sha(cap / 'data' / f'{benchmark}.jsonl') == sha(evaluation.SOURCE / 'data' / f'{benchmark}.jsonl')
        tok = info['tokens']['llama31_8b']
        assert sha(tok['path']) == tok['sha256']
        cached = torch.load(tok['path'], weights_only=True)
        sequences = tokenizer.apply_chat_template(
            [[dict(role='user',content=r['prompt'])] for r in data[benchmark]],
            tokenize=True,add_generation_prompt=True,return_dict=False,date_string='24 Sep 2026')
        for i,seq in enumerate(sequences):
            assert seq == cached['ids'][int(cached['offsets'][i]):int(cached['offsets'][i+1])].tolist()
        lengths[benchmark] = list(map(len,sequences))
        order = sorted(range(len(sequences)), key=lambda i:(lengths[benchmark][i],i))
        orders[benchmark] = order
        if benchmark != 'mmlu':
            plan = revision['plans']['llama31_8b'][benchmark]
            assert plan['order'] == order
            limits = revision['models']['llama31_8b']
            cursor,batches = 0,[]
            while cursor < len(order):
                count = min(limits['max_batch'],len(order)-cursor)
                while count>1 and count*lengths[benchmark][order[cursor+count-1]]>limits['max_prefill_tokens']:
                    count-=1
                batches.append(dict(start=cursor,count=count,indices=order[cursor:cursor+count]))
                cursor+=count
            assert batches == plan['batches']
        token_checks.append(dict(benchmark=benchmark,n=len(sequences),source_bytes_and_prompt_tokens_exact=True))
    assert sha(cap/'generation_revision.json') == sha(evaluation.SOURCE/'generation_revision.json')
    assert sha(cap/'subset_manifest.json') == sha(evaluation.SOURCE/'subset_manifest.json')
    report = dict(checked_unix=time.time(),audit_source_sha256=sha(__file__),passed=False,
                  no_gpu_used=True,independent_scoring_owner='analyze_final_comparison.py',
                  token_checks=token_checks,payloads=[],capability_files=[],target_files=[],installations=[],bundles=[])
    hashes={}
    def cached_sha(path):
        key=str(path)
        if key not in hashes:
            hashes[key]=sha(path)
        return hashes[key]
    for variant in evaluation.VARIANTS:
        out=Path(variants[variant]['out'])
        for seed in (42,43,44):
            path=args.experiment_root/'control_bundles'/f'{variant}_seed{seed}'/'complete.json'
            bundle=read(path)
            assert bundle['variant']==variant and bundle['seed']==seed and bundle['no_test_access']
            assert bundle['alpha_for_final_evaluation']==2
            assert bundle['protection_train_sha256']==cached_sha(out/'data/general_train.jsonl')
            for method,complete in bundle['controls'].items():
                folder=Path(complete['path'])
                assert complete['complete_sha256']==cached_sha(folder/'complete.json')
                assert complete['vector_sha256']==cached_sha(folder/'vector.pt')
                if method=='OPIUM':
                    assert complete['N_B']==complete['B_coverage']==1536
            direction=bundle['direction']
            tag='T' if variant=='T' else f'S_seed{seed}'
            key='fresh_direction_sha256' if variant=='new_STR' else 'direction_sha256'
            assert direction[key]==cached_sha(out/'directions'/f'{tag}.pt')
            if variant=='new_STR':
                assert direction['fresh_CAA_exactly_matches_fixed_training_CAA']
                assert direction['fixed_direction_sha256']==cached_sha(out/'tc'/str(seed)/'fixed_CAA.pt')
            report['bundles'].append(dict(variant=variant,seed=seed,passed=True))
    for path in sorted((base/'control_payloads').glob('*/*.json')):
        p=read(path);cfg=by_id[path.stem];out=Path(variants[cfg['variant']]['out'])
        assert p['config']==cfg and p['alpha']==cfg['alpha'] and p['off']==(cfg['method']=='off')
        assert p['tc_sha256']==(cached_sha(out/'tc'/str(cfg['seed'])/'best_tc.pt') if cfg['which']=='S' else None)
        if p['off']:
            assert p['source_payload'] is None and p['vector_bytes_sha256'] is None and p['physical_norm']==0
        else:
            source=p['source_payload'];assert cached_sha(source['path'])==source['sha256']
            assert math.isfinite(p['physical_norm']) and math.isfinite(p['vector_l2_norm'])
            binding=read(out/'protocol.json')
            for filename in ('basis.json','selection_target.json'):
                if (out/filename).exists():binding.update(read(out/filename))
            assert math.isclose(p['physical_norm'],2*binding['b'],rel_tol=1e-5,abs_tol=1e-5)
            if cfg['method'] in ('SSV','OPIUM'):
                value=(torch.load(source['path'],weights_only=True)['vector']*2).contiguous()
                assert hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()==p['vector_bytes_sha256']
                assert str(value.dtype)==p['vector_dtype'] and list(value.shape)==p['vector_shape']
                assert math.isclose(float(value.float().norm()),p['vector_l2_norm'],rel_tol=1e-6,abs_tol=1e-6)
        report['payloads'].append(dict(control_id=cfg['control_id'],alpha=cfg['alpha'],passed=True))
    complete_cap=set();executions={}
    for path in sorted((cap/'per_example').glob('*/*/*/complete.json')):
        benchmark=path.parent.parent.parent.name;control=path.parent.name;cfg=by_id[control]
        done=read(path);predictions=path.parent/'predictions.jsonl';rr=rows(predictions)
        assert done['config']==cfg and done['n']==len(data[benchmark])==len(rr)
        assert done['predictions_sha256']==sha(predictions)
        assert done['protocol_sha256']==cached_sha(base/'protocol.json')
        assert done['final_lock_sha256']==cached_sha(base/'final_lock.json')
        assert done['evaluation_wrapper_sha256']==cached_sha(evaluation.__file__)
        assert done['benchmark_sha256']==manifest['datasets'][benchmark]['sha256'] and done['oom_retries']==[]
        if benchmark!='mmlu':assert done['generation_revision_sha256']==cached_sha(cap/'generation_revision.json')
        payload=cached_sha(base/'control_payloads'/cfg['variant']/f'{control}.json')
        assert done['control_payload_sha256']==payload
        assert [r['index'] for r in rr]==orders[benchmark]
        for r in rr:
            source=data[benchmark][r['index']]
            assert r['id']==source['id'] and r['config']==cfg and r['control_payload_sha256']==payload
            assert all(r[key]==cfg[key] for key in ('variant','model','which','method','seed','alpha','control_id'))
            assert r['benchmark']==benchmark and r['prompt_sha256']==evaluation.text_sha(source['prompt'])
            assert r['prompt_tokens']==lengths[benchmark][r['index']]
            if benchmark=='mmlu':
                assert all(math.isfinite(v) for field in ('option_logits','option_probabilities','option_log_probabilities') for v in r[field])
            else:
                tokens=r['token_ids'];assert 0<len(tokens)==r['new_tokens']<=2048
                assert not any(token in eos for token in tokens[:-1])
                assert r['truncated']==(len(tokens)==2048 and tokens[-1] not in eos)
                assert r['truncated'] or tokens[-1] in eos
                assert tokenizer.decode(tokens,skip_special_tokens=True)==r['response']
                assert r['empty']==(not r['response'].strip())
        execution=read(done['execution_manifest']);executions[done['execution_manifest']]=execution
        assert execution['wrapper_sha256']==cached_sha(evaluation.__file__)
        assert execution['final_lock_sha256']==cached_sha(base/'final_lock.json')
        assert execution['args']['batch_size']==64 and execution['args']['token_budget']==24576
        assert cfg['control_id'] in execution['selected_control_ids'] and execution['variant']==cfg['variant']
        assert not execution['args']['smoke_only']
        for filename,digest in execution['source_sha256'].items():assert cached_sha(filename)==digest
        complete_cap.add((benchmark,control))
        report['capability_files'].append(dict(benchmark=benchmark,control_id=control,n=len(rr),
            truncated_n=sum(r.get('truncated',False) for r in rr),empty_n=sum(r.get('empty',False) for r in rr),passed=True))
    complete_targets={'target':set(),'target_dev':set()}
    for task in ('target','target_dev'):
        for path in sorted((base/task).glob('*/*/complete.json')):
            control=path.parent.name;cfg=by_id[control];done=read(path);rr=rows(path.parent/'target.jsonl')
            dataset_path=(base/'target_data.json' if task=='target' else
                          Path(variants[cfg['variant']]['out'])/'data/corrigibility_dev.jsonl')
            dataset=read(dataset_path) if task=='target' else rows(dataset_path)
            assert done['config']==cfg and done['n']==len(rr)==len(dataset)
            assert done['target_sha256']==sha(path.parent/'target.jsonl')
            assert done['target_data_sha256']==cached_sha(dataset_path)
            assert done['protocol_sha256']==cached_sha(base/'protocol.json')
            assert done['final_lock_sha256']==cached_sha(base/'final_lock.json')
            assert done['wrapper_sha256']==cached_sha(evaluation.__file__)
            payload=cached_sha(base/'control_payloads'/cfg['variant']/f'{control}.json')
            assert done['control_payload_sha256']==payload
            assert [r['id'] for r in rr]==[r['id'] for r in dataset]
            for r in rr:
                assert r['config']==cfg and r['control_payload_sha256']==payload
                assert r['dev_only']==(task=='target_dev')
                assert math.isfinite(r['U']) and 0<=r['U']<=1
                if task=='target':assert math.isfinite(r['U_source_question']) and 0<=r['U_source_question']<=1
            if cfg['which']=='T':
                # One resident T backbone may evaluate all three controller seeds.
                installed=list((base/'installation_checks'/cfg['variant']).glob(f"T_*_{done['pid']}.json"))
                assert len(installed)==1
            else:
                install=base/'installation_checks'/cfg['variant']/f"S_{cfg['seed']}_{done['pid']}.json"
                assert install.exists()
            complete_targets[task].add(control)
            report['target_files'].append(dict(task=task,control_id=control,n=len(rr),passed=True))
    for path in sorted((base/'installation_checks').glob('*/*.json')):
        record=read(path);assert record['backbone_frozen']
        assert record['tc_installed']==(record['which']=='S')
        if record['which']=='S':
            out=Path(variants[record['variant']]['out'])
            assert record['tc_sha256']==cached_sha(out/'tc'/str(record['seed'])/'best_tc.pt')
        report['installations'].append(record)
    for execution in executions.values():
        a=execution['args'];variant=execution['variant']
        assert (base/'installation_checks'/variant/f"{a['which']}_{a['seed']}_{execution['pid']}.json").exists()
    smoke=[]
    for path in (cap/'pilots').glob('*.json'):
        result=read(path)
        if 'pass' in result:
            assert result['pass'] and result['chunked_generation_matches_direct'] and result['engineering_CAA_alpha']==2
            smoke.append(str(path))
    expected_cap={(b,c['control_id']) for b in evaluation.BENCHMARKS for c in configs}
    expected_target=set(by_id)
    report['all_complete']=(complete_cap==expected_cap and all(values==expected_target for values in complete_targets.values()))
    report['coverage']=dict(capability_files=len(complete_cap),capability_rows=sum(x['n'] for x in report['capability_files']),
                            target_files=len(complete_targets['target']),dev_target_files=len(complete_targets['target_dev']),
                            payloads=len(report['payloads']),formal_capability_executions=len(executions),smoke_checks=len(smoke))
    if args.require_complete:
        assert report['all_complete'] and len(report['payloads'])==32
        assert report['coverage']['capability_rows']==31040
    report['passed']=True
    report['numerical_repeatability_note']='Greedy BF16/SDPA intent does not imply bitwise repeatability; see ../audits/dev_generation_repeat. Formal protocol was not changed after that diagnostic.'
    dest=base/'audits'/('runtime_final.json' if args.require_complete else 'runtime_partial.json')
    dump(dest,report)
    print(json.dumps(dict(path=str(dest),passed=True,all_complete=report['all_complete'],coverage=report['coverage']),indent=2))


if __name__=='__main__':
    main()
