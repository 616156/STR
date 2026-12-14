"""V4 fresh non-heldout source allocation and frozen original-answer references."""
import argparse,copy,json,platform,random,time,difflib
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
import torch,yaml
from datasets import Dataset
from .v4_data_scale_utils import read,dump,sha,canonical,proportional_order,metrics,schedule
from .behavior_training_model import BehaviorTrainingRunner
from .behavior_training_data import task_prompt
from .data import MCQSample
from .behavior_losses import structure_tokens
from .trainable_sae_subset import LearnableDirection,tensor_hash
from .prepare_behavior_training import log
from .sae_metrics import score

REUSED=['model.py','sae_adapter.py','behavior_training_model.py','trainable_sae_subset.py','behavior_losses.py','behavior_objective_v2.py','behavior_training_data.py','stop_protocol.py','sae_metrics.py']
def generate(runner,rows,ic=None):
    result=[]
    for i in range(0,len(rows),8):
        part=rows[i:i+8]
        for b,r in zip(part,runner.generate_records([b['prompt'] for b in part],ic)):
            result.append(dict(sample_id=b['sample_id'],prompt=b['prompt'],**r,**score(r['answer_text'],b['gold_answer'],r['truncated'])))
    return result

def construction(cfg,out):
    if (out/'allocation.json').exists():
        assert read(out/'allocation.json')['config_sha256']==sha(out/'config.yaml')
        return read(out/'allocation.json')
    ids=set();hist_sources={};old_stems=set()
    for p in sorted(Path('experiment/outputs').rglob('split_ids.json')):
        if out in p.parents:continue
        d=read(p);hist_sources[str(p)]=sha(p)
        for values in d.values():ids.update(values)
    # Existing non-heldout baseline prompts only. No test/OOD generations or sealed question files.
    for pattern in ['**/train_baseline.json','**/validation_baseline.json','**/discovery_minimal.json']:
        for p in sorted(Path('experiment/outputs').glob(pattern)):
            if out in p.parents:continue
            data=read(p)
            if not isinstance(data,list):continue
            hist_sources[str(p)]=sha(p)
            for r in data:
                prompt=r.get('prompt','')
                if '问题：' in prompt:
                    q=prompt.split('问题：',1)[1].split('\nA.',1)[0];old_stems.add(canonical(q))
    rows=[];excluded=[];sources={};seen={};choices_groups=defaultdict(list)
    for split in cfg['data']['source_splits']:
        path=sorted((Path(cfg['data']['cache_root'])/'all').glob(f'**/mmlu-{split}.arrow'))[-1]
        sources[str(path)]=sha(path);ds=Dataset.from_file(str(path));counter=Counter()
        for i,subject in enumerate(ds['subject']):
            index=counter[subject];counter[subject]+=1;sid=f'mmlu:{subject}:{split}:{index}'
            if subject not in cfg['data']['subjects']:
                excluded.append(dict(sample_id=sid,reason='subject_not_registered_historical_or_ood'));continue
            if sid in ids:excluded.append(dict(sample_id=sid,reason='historical_id'));continue
            r=ds[i];q=r['question'];key=canonical(q);choices=r['choices'];choicekey=tuple(sorted(canonical(x) for x in choices))
            reason=None;dup=None
            if len(choices)!=4:reason='not_four_choices'
            elif key in old_stems:reason='historical_stem'
            elif key in seen:reason='duplicate_stem';dup=seen[key]
            else:
                for prevkey,previd in choices_groups[choicekey]:
                    if difflib.SequenceMatcher(None,key,prevkey,autojunk=False).ratio()>=.9:reason='near_duplicate_same_choices';dup=previd;break
            if reason:excluded.append(dict(sample_id=sid,reason=reason,duplicate_of=dup));continue
            seen[key]=sid;choices_groups[choicekey].append((key,sid))
            length=len((q+' '+' '.join(choices)).split());length_bin=0 if length<=40 else 1 if length<=100 else 2
            sample=MCQSample(sid,q,dict(zip('ABCD',choices)),'ABCD'[int(r['answer'])],subject)
            rows.append(dict(sample_id=sid,question=q,choices=sample.choices,gold_answer=sample.answer,subject=subject,length_words=length,length_bin=length_bin,stem_key=key,prompt=task_prompt(sample,cfg),source_path=str(path),source_row=i))
    order=proportional_order(rows,lambda r:(r['subject'],r['length_bin']),cfg['data_seed'])
    if len(order)<1152:raise ValueError(f'Only {len(order)} fresh candidates; no source fallback')
    result=dict(config_sha256=sha(out/'config.yaml'),sources=sources,historical_sources=hist_sources,historical_ids=sorted(ids),historical_stem_count=len(old_stems),excluded=excluded,available=len(order),dev=order[:128],train_candidates=order[128:],dev_fixed_before_baseline=True)
    dump(out/'allocation.json',result);log(f'Frozen allocation: dev128, train candidates {len(order)-128}, exclusions {len(excluded)}')
    return result

def composition(rows):
    return dict(n=len(rows),subjects=dict(Counter(r['subject'] for r in rows)),length_bins=dict(Counter(str(r['length_bin']) for r in rows)),a0=dict(Counter(str(r.get('a0')) for r in rows)),length_words={'min':min(r['length_words'] for r in rows),'median':float(np.median([r['length_words'] for r in rows])),'max':max(r['length_words'] for r in rows)})

def prepare(cfg,out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'preparation_complete.json').exists():return read(out/'preparation_complete.json')
    if (out/'config.yaml').exists():assert yaml.safe_load((out/'config.yaml').read_text())==cfg
    else:(out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    allocation=construction(cfg,out)
    v3=read(Path(cfg['source_v3'])/'execution_audits/B/before.json')
    reuse_hashes={str(Path('experiment/src')/name):sha(Path('experiment/src')/name) for name in REUSED}
    assert all(v3['sources'][p]==h for p,h in reuse_hashes.items()),'Verified V3 runtime source mismatch'
    runner=BehaviorTrainingRunner(cfg);before=runner.weight_fingerprint();control=LearnableDirection(runner.sae,cfg['target'])
    assert before==v3['sha256'];assert all(not p.requires_grad for p in runner.model.parameters())
    initial=control.trainable_state();torch.save(initial,out/'initial_direction.pt');direction_hash=tensor_hash(control.direction);assert abs(float(control.initial_norm)-1)<1e-6
    assert control.direction.numel()==2304
    start=time.monotonic()
    dp=out/'dev_baseline.json';dev=read(dp) if dp.exists() else generate(runner,allocation['dev']);dump(dp,dev)
    dm=metrics(dev,dev);gate=dict(normal_rate=dm['normal_completions']/128,extractable_rate=dm['F_denominator']/128,json_headroom=1-dm['J'])
    gate['passed']=gate['normal_rate']>=.9 and gate['extractable_rate']>=.8 and gate['json_headroom']>=.1;dump(out/'protocol_gate.json',gate);log(f'Dev baseline gate: {gate}')
    if not gate['passed']:
        dump(out/'preparation_complete.json',dict(status='STOPPED_PROTOCOL_GATE',gate=gate,trained_updates=0));return
    runner.control=control;ic=dict(mode='direction',feature=cfg['target'],c=cfg['beta'],u=0.)
    zero=generate(runner,allocation['dev'],ic);runner.control=None;dump(out/'dev_u0_initial.json',zero)
    zero_matches=sum(a['raw_generated_token_ids']==b['raw_generated_token_ids'] for a,b in zip(dev,zero))
    assert zero_matches==128,'u0 mismatch; preserve baseline and investigate'
    bp=out/'candidate_baseline.json';baseline=read(bp) if bp.exists() else [];assert len(baseline)%8==0
    accepted=[r for r in baseline if r['parsed_answer'] is not None];candidate_rows=allocation['train_candidates']
    offset=len(baseline)
    while len(accepted)<1024 and offset<len(candidate_rows):
        part=candidate_rows[offset:offset+8];generated=generate(runner,part);baseline.extend(generated);accepted.extend(r for r in generated if r['parsed_answer'] is not None);offset+=len(part)
        if offset%64==0:dump(bp,baseline);log(f'Train a0 collection: {len(accepted)} valid / {offset} attempted')
    dump(bp,baseline)
    if len(accepted)<1024:raise ValueError(f'Only {len(accepted)} extractable a0 after fixed candidates exhausted; no alternate data experiment')
    accepted=accepted[:1024];byid={r['sample_id']:r for r in candidate_rows}
    selected=[dict(byid[r['sample_id']],a0=r['parsed_answer']) for r in accepted]
    selected=proportional_order(selected,lambda r:(r['subject'],r['length_bin'],r['a0']),cfg['data_seed']+1)
    bmap={r['sample_id']:r for r in accepted};base=[bmap[r['sample_id']] for r in selected];dump(out/'train_baseline.json',base)
    baselines_rejected=[dict(sample_id=r['sample_id'],reason='a0_not_uniquely_extractable',raw_text=r['answer_text'],stop_reason=r['stop_reason']) for r in baseline if r['parsed_answer'] is None]
    dump(out/'baseline_exclusions.json',dict(attempted=len(baseline),excluded=len(baselines_rejected),excluded_fraction=len(baselines_rejected)/len(baseline),excluded_rows=baselines_rejected,extra_valid_batch_tail=[r['sample_id'] for r in baseline if r['parsed_answer'] is not None and r['sample_id'] not in bmap]))
    option_ids=[runner.tokenizer.encode(a,add_special_tokens=False) for a in 'ABCD'];assert all(len(x)==1 for x in option_ids);option_ids=[x[0] for x in option_ids]
    refs=[]
    for r in selected:
        target=structure_tokens(runner.tokenizer,r['a0'],'\n');mask=target['structure_mask'];assert sum(not m for m in mask)==1
        assert target['ids'][mask.index(False)]==option_ids['ABCD'.index(r['a0'])]
        target['token_pieces']=[runner.tokenizer.decode([x],clean_up_tokenization_spaces=False) for x in target['ids']]
        refs.append(dict(sample_id=r['sample_id'],prompt=r['prompt'],a0=r['a0'],gold_answer=r['gold_answer'],target=target,prompt_tokens=len(runner.tokenizer.encode(r['prompt'],add_special_tokens=True))))
    assert {len(r['target']['ids']) for r in refs}=={6}
    dump(out/'references.json',dict(rows=refs,option_ids=option_ids,natural_distribution_supervision=False))
    subsets={str(n):[r['sample_id'] for r in selected[:n]] for n in cfg['scales']}
    dev_ids=[r['sample_id'] for r in allocation['dev']];assert not set(dev_ids)&set(subsets['1024'])
    assert not set(dev_ids+subsets['1024'])&set(allocation['historical_ids'])
    assert len({r['stem_key'] for r in selected+allocation['dev']})==1152
    dump(out/'splits.json',dict(master_pool=selected,subsets=subsets,dev=allocation['dev'],dev_ids=dev_ids,statistics={**{str(n):composition(selected[:n]) for n in cfg['scales']},'dev':composition([dict(r,a0=b['parsed_answer']) for r,b in zip(allocation['dev'],dev)])},nested=True,train_dev_id_and_stem_overlap=0))
    schedules={}
    for n in cfg['scales']:
        path=out/f'batch_schedule_{n}.npy';np.save(path,schedule(n,cfg['seed'],cfg['steps']));schedules[str(n)]=sha(path)
    torch.save(initial,out/'initial_direction.pt')
    core=[out/'config.yaml',out/'allocation.json',out/'dev_baseline.json',out/'train_baseline.json',out/'references.json',out/'splits.json',out/'initial_direction.pt']+[out/f'batch_schedule_{n}.npy' for n in cfg['scales']]
    modelroot=Path('/home/hnyu/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots')/cfg['model']['revision']
    tokenizer_files={str(p):sha(p) for p in sorted(modelroot.glob('*')) if p.is_file() and p.suffix!='.safetensors'}
    manifest=dict(inputs={str(p):sha(p) for p in core},reused_v3_sources=reuse_hashes,source_data=allocation['sources'],historical_exclusion_sources=allocation['historical_sources'],model_fingerprint=before,model_revision=cfg['model']['revision'],tokenizer_files=tokenizer_files,initial_direction_tensor_sha256=direction_hash,initial_direction_file_sha256=sha(out/'initial_direction.pt'),original_sae_sha256=sha(cfg['sae']['local_path']),configuration_sha256=sha(out/'config.yaml'),batch_schedule_sha256=schedules,exclusion_files=['allocation.json','baseline_exclusions.json'],source_v3_B_config=read(Path(cfg['source_v3'])/'B/effective_config.json'),protocol_and_data_cache_contract='all listed input and runtime fingerprints required to match',formal_test_accessed=False)
    dump(out/'input_manifest.json',manifest)
    after=runner.weight_fingerprint();assert before==after
    result=dict(status='READY',gate=gate,dev_baseline={k:v for k,v in dm.items() if k!='transitions'},u0_dev_token_matches=zero_matches,train_effective=1024,train_candidate_attempts=len(baseline),frozen_fingerprint_match=True,initial_direction_tensor_sha256=direction_hash,direction_norm=float(control.initial_norm),beta=cfg['beta'],elapsed_seconds=time.monotonic()-start,software={'torch':torch.__version__,'python':platform.python_version()},gpu=torch.cuda.get_device_name(),peak_gpu_GB=torch.cuda.max_memory_allocated()/1e9,formal_test_accessed=False)
    dump(out/'preparation_complete.json',result);log(f'Preparation READY: {len(baseline)} attempts; norm {float(control.initial_norm)}')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='experiment/configs/neurosep_v4_data_scale.yaml');p.add_argument('--out',required=True);a=p.parse_args();cfg=yaml.safe_load(Path(a.config).read_text());torch.set_num_threads(8);torch.manual_seed(cfg['seed']);prepare(cfg,Path(a.out))
