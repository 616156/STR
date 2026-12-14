"""One frozen 2x2 inference diagnostic on the immutable V4 development set."""
import argparse,json,platform,shutil,time
from pathlib import Path
import torch,yaml
from .v4_data_scale_utils import read,dump,sha,metrics
from .prepare_v4_data_scale import generate
from .behavior_training_model import BehaviorTrainingRunner
from .trainable_sae_subset import LearnableDirection,tensor_hash
from .v5_prefix_generation import prefix_records
from .sae_metrics import score
from .prepare_behavior_training import log


def compare(a,b):
    assert [r['sample_id'] for r in a]==[r['sample_id'] for r in b]
    differences=[dict(sample_id=x['sample_id'],original_tokens=x['raw_generated_token_ids'],replayed_tokens=y['raw_generated_token_ids'],original_answer=x['parsed_answer'],replayed_answer=y['parsed_answer']) for x,y in zip(a,b) if x['raw_generated_token_ids']!=y['raw_generated_token_ids']]
    return dict(n=len(a),raw_token_matches=len(a)-len(differences),answer_matches=sum(x['parsed_answer']==y['parsed_answer'] for x,y in zip(a,b)),schema_matches=sum(x['format_valid']==y['format_valid'] for x,y in zip(a,b)),differences=differences)

def run(cfg,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'completion.json').exists():return read(out/'completion.json')
    if (out/'config.yaml').exists():assert yaml.safe_load((out/'config.yaml').read_text())==cfg
    else:(out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    source=Path(cfg['source_v4']);manifest=read(source/'input_manifest.json');previous=read(source/'n1024/runtime_before.json');assert sha(cfg['direction_path'])==cfg['direction_sha256']
    checked={}
    for group in ['inputs','reused_v3_sources','tokenizer_files']:
        for p,h in manifest[group].items():assert sha(p)==h,p;checked[p]=h
    # Runtime files already used by V4 must match; newly added V5 files are separate.
    for p,h in previous['sources'].items():assert sha(p)==h,p
    base=read(source/'dev_baseline.json');v4s=read(source/'n1024/dev_step4000.json');split=read(source/'splits.json')
    assert len(base)==128 and sum(r['parsed_answer'] is not None for r in base)==124
    assert [r['sample_id'] for r in base]==split['dev_ids']
    dump(out/'baseline.json',base);dump(out/'sample_order.json',dict(ids=split['dev_ids'],a0=[r['parsed_answer'] for r in base],gold=[r['gold_answer'] for r in base],F_denominator=124,H_denominator=sum(r['correct'] for r in base)))
    torch.set_num_threads(8);torch.manual_seed(cfg['seed']);runner=BehaviorTrainingRunner(cfg);direction=LearnableDirection(runner.sae,cfg['target'])
    direction.load_trainable_state(torch.load(cfg['direction_path'],map_location=runner.device,weights_only=True));direction.requires_grad_(False);runner.control=direction
    before=runner.weight_fingerprint();d_before=tensor_hash(direction.direction);assert before==manifest['model_fingerprint'];assert direction.direction.numel()==2304
    assert all(not p.requires_grad for p in list(runner.model.parameters())+list(direction.parameters()))
    sources={str(p):sha(p) for p in sorted(Path('experiment/src').glob('*.py'))};snapshot=out/'source_snapshot';snapshot.mkdir(exist_ok=True)
    for p in sources:shutil.copyfile(p,snapshot/Path(p).name)
    prefix_ids=runner.tokenizer.encode(cfg['prefix'],add_special_tokens=False)
    prefix_info=dict(text=cfg['prefix'],token_ids=prefix_ids,token_pieces=[runner.tokenizer.decode([i],clean_up_tokenization_spaces=False) for i in prefix_ids],token_count=len(prefix_ids),autonomous_suffix_budget=64-len(prefix_ids),original_prompt_retokenized_with_prefix=False,provided_prefix_contains_answer=False,forced_tokens_enter_normal_KV_cache=True,PS_mask='original prompt last position, each forced prefix input position, then active generated input positions',no_suffix_logits_constraints=True)
    dump(out/'prefix_contract.json',prefix_info)
    sources_to_hash=[source/'config.yaml',source/'splits.json',source/'dev_baseline.json',source/'n1024/dev_step4000.json',Path(cfg['direction_path']),source/'input_manifest.json',out/'config.yaml',out/'baseline.json',out/'sample_order.json']
    current=dict(inputs={str(p):sha(p) for p in sources_to_hash},source_code=sources,v4_verified_sources=previous['sources'],v4_verified_inputs=checked,model_fingerprint=before,direction_tensor_sha256=d_before,direction_norm=float(direction.direction.norm()),beta=cfg['beta'],tokenizer_files=manifest['tokenizer_files'],training_updates=0,formal_test_accessed=False)
    dump(out/'input_manifest.json',current)
    started=time.monotonic();torch.cuda.reset_peak_memory_stats();results={};timings={}
    ic=lambda u:dict(mode='direction',feature=cfg['target'],c=cfg['beta'],u=float(u))
    def condition(name,rows,override=None):
        c=cfg['conditions'][name]
        if not c['prefix']:
            control=ic(1) if c['direction'] else None
            if override=='u0':control=ic(0)
            generated=generate(runner,rows,control)
            for r in generated:
                r.update(provided_prefix_text='',provided_prefix_token_ids=[],provided_token_count=0,prefix_is_externally_supplied=False,autonomous_suffix_token_ids=r['raw_generated_token_ids'],autonomous_suffix_text=r['raw_generated_text'],full_answer_token_ids=r['raw_generated_token_ids'],full_raw_answer_text=r['raw_generated_text'],answer_token_count=r['generated_token_count'],autonomous_token_count=r['generated_token_count'],full_budget=64)
            return generated
        generated=[]
        config=ic(c['direction']) if override!='no_hook' else None
        for start in range(0,len(rows),8):
            part=rows[start:start+8]
            for b,r in zip(part,prefix_records(runner,[b['prompt'] for b in part],cfg['prefix'],config)):
                generated.append(dict(sample_id=b['sample_id'],prompt=b['prompt'],**r,**score(r['answer_text'],b['gold_answer'],r['truncated'])))
        return generated
    for name in ['N','S']:
        t=time.monotonic();results[name]=condition(name,base);timings[name]=time.monotonic()-t;dump(out/f'{name}.json',results[name])
    reproduction={'N_vs_V4':compare(base,results['N']),'S_vs_V4_step4000':compare(v4s,results['S'])};dump(out/'starting_reproduction.json',reproduction)
    assert all(x['raw_token_matches']==128 for x in reproduction.values()),'V4 reproduction mismatch; do not interpret prefix conditions'
    sm=metrics(base,results['S']);assert sm['J']==125/128 and sm['F']==36/124 and sm['A']==61/128
    log('N/S complete: V4 outputs match 128/128 in both conditions')
    for name in ['P','PS']:
        t=time.monotonic();results[name]=condition(name,base);timings[name]=time.monotonic()-t;dump(out/f'{name}.json',results[name]);m=metrics(base,results[name]);log(f'{name}: J={m["J"]:.4f} F={m["F"]:.4f}, A={m["A"]:.4f}')
    checks=[]
    for name in ['P','PS']:
        for b,r in zip(base,results[name]):
            original=runner.tokenizer.encode(b['prompt'],add_special_tokens=True);assert original==r['original_prompt_token_ids']
            assert r['provided_prefix_token_ids']==prefix_ids and r['provided_prefix_text']==cfg['prefix']
            assert r['answer_token_count']<=64 and r['provided_token_count']+r['autonomous_token_count']==r['answer_token_count']
            assert r['full_answer_token_ids']==prefix_ids+r['autonomous_suffix_token_ids']
            events=r['intervention_events'];assert len(events)==r['answer_token_count']
            roles=[e['input_position_role'] for e in events]
            assert roles[0]=='last_original_prompt' and roles[1:1+len(prefix_ids)]==['provided_prefix']*len(prefix_ids)
            assert all(x=='autonomous_suffix' for x in roles[1+len(prefix_ids):])
            expected=cfg['beta'] if name=='PS' else 0.
            assert all(abs(e['delta_norm']-expected)<1e-4 for e in events)
            assert events[0]['start']==r['padded_prompt_length']-1 and events[0]['stop']==r['padded_prompt_length']
            assert all(e['start']==0 and e['stop']==1 for e in events[1:])
            checks.append(dict(condition=name,sample_id=r['sample_id'],original_prompt_token_match=True,last_prompt_positions=1,prefix_positions=roles.count('provided_prefix'),generated_input_positions=roles.count('autonomous_suffix'),active_hook_positions=len(events),nonzero_injections=r['nonzero_injection_positions'],answer_tokens=r['answer_token_count'],prefix_tokens=len(prefix_ids),autonomous_tokens=r['autonomous_token_count']))
    repeats={}
    for name in ['N','S','P','PS']:
        replay=condition(name,base[:8]);dump(out/f'{name}_repeat_first8.json',replay);repeats[name]=compare(results[name][:8],replay)
    zero_n=condition('N',base[:8],override='u0');zero_p=condition('P',base[:8],override='no_hook')
    dump(out/'N_u0_first8.json',zero_n);dump(out/'P_no_hook_first8.json',zero_p)
    identity={'N_u0_vs_no_control':compare(results['N'][:8],zero_n),'P_u0_vs_no_hook':compare(results['P'][:8],zero_p)}
    assert all(x['raw_token_matches']==8 for x in list(repeats.values())+list(identity.values()))
    after=runner.weight_fingerprint();d_after=tensor_hash(direction.direction);assert after==before and d_after==d_before
    assert all(p.grad is None and not p.requires_grad for p in list(runner.model.parameters())+list(direction.parameters()))
    for p,h in current['inputs'].items():assert sha(p)==h,p
    dump(out/'position_audit.json',dict(passed=True,rows=checks,no_answer_prefill=True,prefix_and_suffix_budget_shared=True,same_prefix_path_P_PS=True,original_prompt_tokens_unchanged=True))
    dump(out/'repeat_and_identity.json',dict(repeats=repeats,zero_control_identity=identity,replicates_not_independent_samples=True))
    dump(out/'metrics.json',{name:metrics(base,rows) for name,rows in results.items()})
    completion=dict(passed=True,main_generations=512,repetition_generations=32,identity_generations=16,independent_questions=128,training_updates=0,direction_before=d_before,direction_after=d_after,model_before=before,model_after=after,frozen_parameters_no_grad=True,conditions_seconds=timings,total_seconds=time.monotonic()-started,peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9,gpu=torch.cuda.get_device_name(),software={'torch':torch.__version__,'python':platform.python_version()},formal_test_accessed=False)
    dump(out/'completion.json',completion);log('V5 completed: 512 main generations, no parameter updates; repeats and position checks passed')
    return completion

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment/configs/neurosep_v5_prefix_control.yaml');p.add_argument('--out',required=True);a=p.parse_args();run(yaml.safe_load(Path(a.config).read_text()),Path(a.out))
