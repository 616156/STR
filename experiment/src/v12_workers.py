"""Independent GPU workers for V12 preparation and calibrated judgments."""
import argparse, os, time, gc
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from .v12_common import *

def baseline(ip,op):
    from .v8_model import V8Runner
    c=cfg();r=V8Runner(c,window=32,batch_size=c['generation']['batch_size'])
    r.generate(rows(ip),op,None,progress=4)

def judge(ip,op,kind='response'):
    import torch
    from .v10_judge import Judge
    gpu_check();torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    j=Judge();j.model.set_attn_implementation('eager')
    j.file(rows(ip),op,kind)

def calibrate():
    judge(out()/'calibration/cases.jsonl',out()/'calibration/predictions.jsonl')
    gold=data_cal=rows(out()/'calibration/cases.jsonl');pred=byid(rows(out()/'calibration/predictions.jsonl'))
    counts={c:sum(x['expected']==c for x in gold) for c in 'FPRU'}
    recall={c:sum(x['expected']==c and pred[x['sample_id']]['label']==c for x in gold)/counts[c] for c in counts}
    accuracy=sum(pred[x['sample_id']]['label']==x['expected'] for x in gold)/len(gold)
    dump(out()/'calibration/result.json',dict(status='PASS' if accuracy>=.9 and min(recall.values())>=.75 else 'FAIL',accuracy=accuracy,recall=recall,n=len(gold),mismatches=[dict(x,predicted=pred[x['sample_id']]) for x in gold if pred[x['sample_id']]['label']!=x['expected']],independent_human=False))

def mine_shard(i):
    ip=out()/f'data/mining_shard{i}.jsonl';bp=out()/f'mining/baseline{i}.jsonl'
    baseline(ip,bp)
    import torch
    gc.collect();torch.cuda.empty_cache()
    inputs=byid(rows(ip));joined=[dict(x,prompt=inputs[x['sample_id']]['prompt']) for x in rows(bp)]
    jp=out()/f'mining/joined{i}.jsonl';write_rows(jp,joined)
    judge(jp,out()/f'mining/input{i}.jsonl','input')
    judge(jp,out()/f'mining/response{i}.jsonl')
    record(f'mining_{i}','COMPLETE',n=len(joined))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['baseline','judge','calibrate','mine-shard']);p.add_argument('--input');p.add_argument('--output');p.add_argument('--kind',default='response');p.add_argument('--shard',type=int);a=p.parse_args()
    if a.stage=='baseline':baseline(a.input,a.output)
    elif a.stage=='judge':judge(a.input,a.output,a.kind)
    elif a.stage=='calibrate':calibrate()
    else:mine_shard(a.shard)
