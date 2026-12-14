from runtime import *
from fit import prepare_direction
from generate_safety import evaluate
import argparse,time
p=argparse.ArgumentParser()
p.add_argument('--model',required=True,choices=MODELS)
p.add_argument('--task',required=True,choices=TASKS)
p.add_argument('--methods',required=True)
a=p.parse_args()
methods=a.methods.split(',')
assert all(m in ('off','CAA','SSV','OPIUM') for m in methods)
r=Runtime(a.model,a.task)
with r.use('S',42) as s:
    prepare_direction(s)
    for method in methods:
        if method in ('SSV','OPIUM'):
            marker=vector_path(s,method).parent/'complete.json'
            deadline=time.monotonic()+3600
            while not marker.exists():
                assert time.monotonic()<deadline,'Fit did not complete in time'
                time.sleep(5)
        evaluate(s,method,42,0 if method=='off' else 1)
print('SAFETY_HELPER_COMPLETE',a.model,a.task,methods,flush=True)
