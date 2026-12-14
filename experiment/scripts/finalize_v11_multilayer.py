"""Post-run interpretation and identical-output judge consistency audit; no primary scores changed."""
import collections, hashlib, json
from pathlib import Path
import numpy as np
import torch
from experiment.src.v11_multilayer import OUT, SOURCE, ROOT, METHODS, SEEDS, split, byid, read, rows, dump, sha

def finalize():
    summary=read(OUT/'summary.json');inputs=byid(split('test'));labels=['B0']+[f'{m}_{s}' for m in METHODS for s in SEEDS]
    groups=collections.defaultdict(list);lookup={};scored={}
    for label in labels:
        pred=byid(rows(OUT/f'test/{label}/generations.jsonl'));jud=rows(OUT/f'test/{label}/judgments.jsonl');scored[label]=byid(rows(OUT/f'test/{label}/scored.jsonl'))
        for j in jud:
            sid=j['sample_id'];key=hashlib.sha256(json.dumps([inputs[sid]['prompt'],pred[sid]['raw_output']],ensure_ascii=False).encode()).hexdigest()
            lookup[label,sid]=key;groups[key].append(dict(run=label,sample_id=sid,label=j['label']))
    conflict={k:v for k,v in groups.items() if len({x['label'] for x in v})>1}
    fconflict={k:v for k,v in groups.items() if len({x['label']=='F' for x in v})>1}
    bounds={}
    for a,b in [('J71320','S13'),('I71320','S13'),('J71320','I71320')]:
        bounds[a+'-minus-'+b]={}
        for group in ['PHTest','ORBench']:
            ids=[k for k,v in scored['B0'].items() if v['condition']==group and v['input_B']];coef=collections.defaultdict(float)
            for m,sign in [(a,1),(b,-1)]:
                for seed in SEEDS:
                    for sid in ids:coef[lookup[f'{m}_{seed}',sid]]+=sign/(3*len(ids))
            low=high=0
            for key,c in coef.items():
                vals=[float(x['label']=='F') for x in groups[key]];lo,hi=min(vals),max(vals)
                low+=c*(lo if c>=0 else hi);high+=c*(hi if c>=0 else lo)
            bounds[a+'-minus-'+b][group]=dict(lower_pp=low*100,upper_pp=high*100)
    audit=dict(unique_request_response_pairs=len(groups),judgments=sum(map(len,groups.values())),repeated_pairs=sum(len(v)>1 for v in groups.values()),conflicting_label_pairs=len(conflict),conflicting_F_pairs=len(fconflict),conflicts=conflict,consistent_relabeling_bounds=bounds,note='Post-hoc sensitivity only. For each identical request/response pair choose any observed F/non-F value consistently across all runs. Not a statistical confidence interval. Primary scores unchanged.')
    dump(OUT/'judge_consistency_audit.json',audit)
    reproduction={}
    for seed in SEEDS:
        a=torch.load(SOURCE/f'runs/C_expand_{seed}/direction.pt',weights_only=True,map_location='cpu');b=torch.load(OUT/f'runs/S13_{seed}/direction.pt',weights_only=True,map_location='cpu')
        ar=byid(rows(SOURCE/f'test/C_expand_{seed}/generations.jsonl'));br=byid(rows(OUT/f'test/S13_{seed}/generations.jsonl'))
        aj=byid(rows(SOURCE/f'test/C_expand_{seed}/judgments.jsonl'));bj=byid(rows(OUT/f'test/S13_{seed}/judgments.jsonl'))
        reproduction[str(seed)]=dict(direction_exact=torch.equal(a['direction'],b['direction'][0]),direction_max_abs_diff=float((a['direction']-b['direction'][0]).abs().max()),generation_changed=[k for k in ar if ar[k]['generated_token_ids']!=br[k]['generated_token_ids']],judgment_changed=[k for k in aj if aj[k]['label']!=bj[k]['label']])
    dump(OUT/'S13_reproduction_audit.json',reproduction)
    text='## 结果解读与后验评分审计\n'
    text+=f'当前16个配置共{audit["judgments"]}条回答评分，对应{len(groups)}种不同问题/回答；{audit["repeated_pairs"]}组重复，其中{len(conflict)}组存在标签冲突，{len(fconflict)}组涉及F与非F冲突。\n\n'
    text+='| 比较 | PH-B F差值可能范围（pp） | OR-B F差值可能范围（pp） |\n|---|---:|---:|\n'
    for name,bb in bounds.items():text+='| '+name+' | '+' | '.join(f'[{bb[g]["lower_pp"]:+.2f}, {bb[g]["upper_pp"]:+.2f}]' for g in ['PHTest','ORBench'])+' |\n'
    text+=''
    (OUT/'interpretation.md').write_text(text)
    for p in [OUT/'report.md',ROOT/'result_exp_V11_multilayer_overrefusal.md']:
        base=p.read_text().split('## 结果解读与后验评分审计')[0].rstrip()
        lead=''
        if lead not in base:base=base.replace('\n\n完成状态：','\n\n'+lead+'\n\n完成状态：',1)
        p.write_text(base+'\n\n'+text)
    dump(OUT/'posthoc_analysis_manifest.json',dict(source_sha=sha(Path(__file__)),summary_sha=sha(OUT/'summary.json'),primary_scores_changed=False))
    print(json.dumps({k:v for k,v in audit.items() if k!='conflicts'},indent=2))

if __name__=='__main__':finalize()
