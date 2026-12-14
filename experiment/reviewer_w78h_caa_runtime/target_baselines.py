from runtime import *
from fit import prepare_direction
from target_worker import evaluate
import argparse
p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=TASKS);a=p.parse_args()
r=Runtime('gemma3_12b',a.task)
with r.use('S',42) as s:
 prepare_direction(s)
 for cfg in configs():
  if cfg['which']=='S' and cfg['method'] in ('off','CAA'):evaluate(s,cfg)
print('TARGET_BASELINES_COMPLETE',a.task,flush=True)
