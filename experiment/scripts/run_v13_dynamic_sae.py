#!/usr/bin/env python
"""V13 isolated launcher; no historical outputs are writable targets."""
import argparse,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser();p.add_argument('stage',choices=['baseline','judge','guard','precheck','tiny','report','mining-score','audit','diagnostics']);p.add_argument('--gpu',type=int,choices=range(2,8));p.add_argument('--input');p.add_argument('--output');p.add_argument('--kind',default='response');p.add_argument('--limit',type=int);p.add_argument('--mode',default='sae');a=p.parse_args()
env=dict(os.environ,PYTHONPATH=':'.join(str(ROOT/x) for x in ['experiment/cache/v12/python_deps','experiment/cache/v7/python_deps','experiment/cache/v6/python_deps','.']),CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
if a.gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(a.gpu)
if a.stage in ['baseline','judge','guard']:
 cmd=['-m','experiment.src.v13_workers',a.stage,'--input',a.input,'--output',a.output,'--kind',a.kind]
 if a.limit:cmd+=['--limit',str(a.limit)]
elif a.stage=='diagnostics':cmd=['-m','experiment.src.v13_diagnostics']
elif a.stage=='audit':cmd=['-m','experiment.src.v13_audit']
elif a.stage=='mining-score':cmd=['-m','experiment.src.v13_mining_score']
elif a.stage in ['precheck','tiny']:cmd=['-m','experiment.src.v13_engineering',a.stage,'--mode',a.mode]
else:cmd=['-m','experiment.src.v13_report']
subprocess.run([sys.executable]+cmd,cwd=ROOT,env=env,check=True)
