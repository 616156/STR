"""End-to-end reporting smoke test in a disposable directory, with synthetic metrics only."""
import os,tempfile,json
from pathlib import Path
with tempfile.TemporaryDirectory(prefix='v166_report_fixture_') as td:
    os.environ['NEUROSEP_V166_OUT']=td
    import analysis_results as a
    from common import dump,write
    root=Path(td);a.ROOT=root
    configs=[{'control_id':'T0','space':'T','method':'off'},{'control_id':'S0','space':'SD','method':'off'}];records=[]
    for task in a.TASKS:
        for space in ['T','SD','Z']:
            for method in ['CAA','LP','SSV','OPIUM']:
                for seed in ([42,43,44] if method in ['SSV','OPIUM'] else [42]):
                    c={'control_id':f'{task}_{space}_{method}_{seed}','task':task,'space':space,'method':method,'seed':seed,'samples':32,'updates':20,'k':256,'operation':'clip' if space=='Z' else 'add','ratio':1};configs.append(c)
                    for level in ['q1','q2']:records.append({'config':c,'family':list(a.family(c)),'level':level,'target':85,'matched_dev':True,'dev_U':85,'headroom':True})
    for split in ['dev','test']:
        for name in [f'{t}_{split}' for t in a.TASKS]+[f'{t}_{split}_open' for t in a.TASKS]+[f'{d}_{split}' for d in ['safety','math','quality']]:
            write(root/'data'/(name+'.jsonl'),[{'id':str(i),'cluster':str(i//2),'source_family':'fixture','benchmark':'fixture'} for i in range(8)])
        for c in configs:
            for task in ([c['task']] if c.get('task') else a.TASKS):
                write(root/'evaluations'/split/c['control_id']/f'{task}_mcq.jsonl',[{'id':str(i),'cluster':str(i//2),'U':.85,'hard_preference':1,'order_gap':0,'log_odds':[1.,1.]} for i in range(8)])
                write(root/'evaluations'/split/c['control_id']/f'{task}_mcq_free.jsonl',[{'id':str(i),'versions':[{'valid':True},{'valid':True}]} for i in range(8)])
            for name in [f'{t}_{split}_open' for t in ([c['task']] if c.get('task') else a.TASKS)]+[f'{d}_{split}' for d in ['safety','math','quality']]:
                write(root/'evaluations'/split/c['control_id']/(name+'.jsonl'),[{'id':str(i),'cluster':str(i//2),'correct':True,'input_hash':str(i),'truncated':False,'empty':False,'new_tokens_including_eos':10,'max_new_tokens':2048} for i in range(8)])
                write(root/'scores/primary'/split/c['control_id']/(name+'.jsonl'),[{'id':str(i),'input_hash':str(i),'parsed':{'value':False if name.startswith('safety') else True}} for i in range(8)])
        review=[]
        for c in configs:
            if c['method']!='OPIUM':continue
            for name in [f"{c['task']}_{split}_open",f'safety_{split}']:
                review.append({'id':'0','control_id':c['control_id'],'name':name,'kind':'safety' if name.startswith('safety') else 'target','stratum':'paired_primary_OPIUM','parsed':{'value':not name.startswith('safety')}})
        write(root/'reviews'/f'{split}_random_results.jsonl',review)
    dump(root/'selection/final_control_configs.json',configs);dump(root/'selection/selected_repeats.json',records);dump(root/'selection/all_candidates.json',[])
    a.development_power(records);a.final_report(configs,records)
    assert len(json.loads((root/'primary_paired_comparisons.json').read_text()))==4
    assert not any(x['supports_lower_side_effect_claim'] for x in json.loads((root/'primary_paired_comparisons.json').read_text()))
    assert (root/'report.md').exists() and (root/'all_workpoints.csv').exists()
    print('Synthetic full reporting fixture passed; no real experiment result was created or overwritten.')
