"""Independent record/checkpoint integrity checks for V6."""
import argparse,collections
from pathlib import Path
import torch
from experiment.src.v6_faithfulness_metrics import read,read_rows,dump,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);issues=[]
    for path,h in read(out/'data_ready.json')['files'].items():
        if sha(path)!=h:issues.append('data hash changed: '+path)
    split=read(out/'split_manifest.json')['splits'];sets={k:set(v) for k,v in split.items()}
    assert not (sets['train']&sets['dev'] or sets['train']&sets['test'] or sets['dev']&sets['test'])
    runs=[]
    for method in ['B2','B3','B4','B5','B6','B7']:
        for seed in [42,43,44]:
            folder=out/'runs'/method/str(seed)
            if not (folder/'complete.json').exists():issues.append(f'missing run {method}/{seed}');continue
            z=read(folder/'complete.json');assert z['steps']==z['adam_step']==2000 and z['model_fingerprint_before']==z['model_fingerprint_after']
            assert z['total_exposures']==(8000 if method=='B2' else 16000)
            for step in [500,1000,1500,2000]:
                cp=torch.load(folder/f'checkpoint_step{step}.pt',map_location='cpu',weights_only=False)
                assert cp['step']==step and abs(float(cp['direction'].norm())-1)<1e-5
                for state in cp['optimizer']['state'].values():assert int(state['step'])==step
                ev=read(folder/f'evaluation_step{step}.json');assert len(ev)==4
                for e in ev:
                    if method not in ['B5','B6']:assert not any(g.startswith('D') for g in e['metrics'])
            runs.append(z)
    if (out/'selection_lock.json').exists():
        lock=read(out/'selection_lock.json');assert sha(out/'selected_configs.json')==lock['sha256']
        for path,h in lock['checkpoint_sha256'].items():assert sha(path)==h
    else:issues.append('selection not locked')
    for name in ['test_worker0_complete.json','test_worker1_complete.json','paired_statistics.json']:
        if not (out/name).exists():issues.append('missing '+name)
    baseline=out/'baseline'/'test.jsonl'
    if baseline.exists():
        expected={r['sample_id'] for r in read_rows(out/'data'/'test.jsonl')};assert {r['sample_id'] for r in read_rows(baseline)}==expected
        for path in (out/'test').glob('**/predictions.jsonl'):
            rows=read_rows(path);assert {r['sample_id'] for r in rows}==expected
            assert all(0<len(r['generated_token_ids'])<=64 for r in rows)
    result=dict(status='PASS' if not issues else 'INCOMPLETE',issues=issues,formal_completed_runs=len(runs),formal_updates=sum(r['steps'] for r in runs),data_split_disjoint=True)
    dump(out/'completion_audit.json',result);print(result)
    if issues:raise SystemExit(2)

if __name__=='__main__':main()
