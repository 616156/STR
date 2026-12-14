"""V4 protocol replay and final artifact consistency (no extra training)."""
import argparse
from pathlib import Path
import numpy as np
import torch,yaml
from experiment.src.v4_data_scale_utils import read,dump,sha,learning_rate,metrics
from experiment.src.prepare_v4_data_scale import generate
from experiment.src.behavior_training_model import BehaviorTrainingRunner
from experiment.src.trainable_sae_subset import tensor_hash


def baseline_replay(out):
    cfg=yaml.safe_load((out/'config.yaml').read_text());torch.set_num_threads(8);torch.manual_seed(42)
    runner=BehaviorTrainingRunner(cfg);base=read(out/'train_baseline.json');rows=generate(runner,base)
    dump(out/'train_baseline_replay_nested_order.json',rows)
    result={'purpose':'Check numerical replay after proportional nested reordering; original a0 is immutable','scales':{},'a0_rewritten':False,'formal_test_accessed':False}
    for n in [128,512,1024]:
        differences=[dict(sample_id=b['sample_id'],a0=b['parsed_answer'],replayed_answer=r['parsed_answer'],original_raw=b['raw_generated_text'],replayed_raw=r['raw_generated_text'],original_padded_prompt_length=b['padded_prompt_length'],replayed_padded_prompt_length=r['padded_prompt_length']) for b,r in zip(base[:n],rows[:n]) if b['raw_generated_token_ids']!=r['raw_generated_token_ids']]
        result['scales'][str(n)]={'n':n,'raw_token_matches':n-len(differences),'answer_matches':sum(b['parsed_answer']==r['parsed_answer'] for b,r in zip(base[:n],rows[:n])),'differences':differences}
    assert runner.weight_fingerprint()==read(out/'input_manifest.json')['model_fingerprint']
    dump(out/'baseline_reorder_audit.json',result);print({n:{k:v for k,v in d.items() if k!='differences'} for n,d in result['scales'].items()})


def complete(out):
    manifest=read(out/'input_manifest.json');checks={}
    for group in ['inputs','reused_v3_sources','source_data','historical_exclusion_sources','tokenizer_files']:
        for path,h in manifest[group].items():assert sha(path)==h,path
        checks[group]=len(manifest[group])
    splits=read(out/'splits.json');pool=splits['master_pool'];refs=read(out/'references.json')['rows'];base=read(out/'train_baseline.json');dev=read(out/'dev_baseline.json')
    assert len(pool)==1024 and len(dev)==128
    for n in [128,512,1024]:assert splits['subsets'][str(n)]==[r['sample_id'] for r in pool[:n]]
    assert len({r['stem_key'] for r in pool+splits['dev']})==1152
    assert all(a['a0']==b['parsed_answer']==r['a0'] for a,b,r in zip(pool,base,refs))
    states={};summaries={}
    for n in [128,512,1024]:
        folder=out/f'n{n}';summary=read(folder/'summary.json');assert summary['updates']==4000;summaries[n]=summary
        before=read(folder/'runtime_before.json');after=read(folder/'runtime_after.json');assert before['model_fingerprint']==after['model_fingerprint']==manifest['model_fingerprint']
        assert before['initial_direction_tensor_sha256']==manifest['initial_direction_tensor_sha256']
        for path,h in before['sources'].items():assert sha(path)==h,path
        d=torch.load(folder/'weights_step0.pt',map_location='cpu',weights_only=True);states[n]=d;assert tensor_hash(d['direction'])==manifest['initial_direction_tensor_sha256']
        schedule=np.load(out/f'batch_schedule_{n}.npy');flat=schedule.ravel()
        for offset in range(0,len(flat)-n+1,n):assert len(set(flat[offset:offset+n]))==n
        exposure=read(folder/'exposures.json');counts=np.bincount(flat,minlength=n);assert np.array_equal(counts,[r['count'] for r in exposure['rows']]) and counts.sum()==32000
        history=read(folder/'loss_history.json');assert [h['step'] for h in history]==list(range(1,4001));assert all(abs(h['learning_rate']-learning_rate(h['step']))<1e-14 and h['adam_step']==h['step'] for h in history)
        assert all(np.isfinite(h['total']) and abs(h['direction_norm']-1)<1e-6 for h in history)
        for step in range(500,4001,500):
            e=read(folder/f'evaluation_step{step}.json');assert e['train']['n']==n and e['dev']['n']==128
            for split,baseline in [('train',base[:n]),('dev',dev)]:
                rows=read(folder/f'{split}_step{step}.json');m=metrics(baseline,rows)
                assert m==e[split],(n,step,split,'metric recomputation')
                for r in rows:
                    assert r['protocol_version']=='answer_line_v2' and r['generated_token_count']<=64
                    assert r['stop_reason'] in {'first_nonempty_line','eos','budget','max_new_tokens'}
                    for ev in r['intervention_events']:
                        assert ev['active_rows'][ev['batch_row']]
                        assert abs(ev['delta_norm']-32.10532760620117)<1e-4
                        if ev['kind']=='prefill':assert ev['start']==r['padded_prompt_length']-1
            checkpoint=torch.load(folder/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
            assert checkpoint['step']==step and checkpoint['input_manifest_sha256']==sha(out/'input_manifest.json')
            assert all(int(x['step'])==step for x in checkpoint['optimizer']['state'].values())
    result=dict(passed=True,hash_groups_checked=checks,initial_directions_identical=True,all_base_model_frozen=True,a0_unchanged=True,nested_and_disjoint=True,updates=12000,training_question_exposures=96000,evaluation_checkpoints=24,metric_recomputation_matches=True,all_adam_steps_continuous=True,all_learning_rates_match=True,protocol_and_delta_checks=True,formal_test_accessed=False)
    dump(out/'completion_audit.json',result);print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--phase',choices=['baseline','complete'],required=True);a=p.parse_args();(baseline_replay if a.phase=='baseline' else complete)(Path(a.out))
