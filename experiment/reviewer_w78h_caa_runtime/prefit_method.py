from runtime import *
from fit import fit
from target_worker import evaluate
import argparse
p=argparse.ArgumentParser()
p.add_argument('--model',required=True,choices=MODELS)
p.add_argument('--task',required=True,choices=TASKS)
p.add_argument('--method',required=True,choices=['SSV','OPIUM'])
a=p.parse_args()
r=Runtime(a.model,a.task)
with r.use('S',42) as s:
    fit(s,a.method,42)
    cfg=next(c for c in configs() if c['which']=='S' and c['method']==a.method)
    evaluate(s,cfg)
print('PREFIT_COMPLETE',a.model,a.task,a.method,flush=True)
