#!/usr/bin/env python
"""Auditable V12 stage entrypoints. Formal training is gated, never implicit."""
import argparse,subprocess,sys,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiment.src.v12_common import *
p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','mining','engineering','extract','adapt','tiny','candidates-extract','candidates-discover','effects','replay','score','audit','report','formal']);p.add_argument('--gpu',type=int,choices=range(2,8));p.add_argument('--layer',type=int,choices=[6,12,19],default=12);p.add_argument('--shard',type=int,choices=range(4),default=0);a=p.parse_args()
env=dict(os.environ,PYTHONPATH=':'.join(str(ROOT/x) for x in ['experiment/cache/v12/python_deps','experiment/cache/v7/python_deps','experiment/cache/v6/python_deps','.']),CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
if a.gpu is not None:env['CUDA_VISIBLE_DEVICES']=str(a.gpu)
commands={'prepare':['-m','experiment.src.v12_data'],'mining':['-m','experiment.src.v12_workers','mine-shard','--shard',str(a.shard)],'engineering':['-m','experiment.src.v12_precheck'],'extract':['-m','experiment.src.v12_sae','extract'],'adapt':['-m','experiment.src.v12_sae','adapt','--layer',str(a.layer)],'tiny':['-m','experiment.src.v12_dense_tiny','--layer',str(a.layer)],'candidates-extract':['-m','experiment.src.v12_candidates','extract'],'candidates-discover':['-m','experiment.src.v12_candidates','discover','--layer',str(a.layer)],'effects':['-m','experiment.src.v12_effect_pilot','--layer',str(a.layer)],'replay':['-m','experiment.src.v12_replay_effects','--layer',str(a.layer)],'score':['-m','experiment.src.v12_score_pilot'],'audit':['-m','experiment.src.v12_final_audit'],'report':[str(ROOT/'experiment/scripts/report_v12_sae_causal.py')]}
if a.stage=='formal':
    gate=read(out()/'data_gate.json')
    raise SystemExit(f"Formal A/B unavailable: {gate['status']}, verified R={gate['verified_R']}; protocol minimum64. See report; no unexecuted method is presented as a result.")
subprocess.run([sys.executable]+commands[a.stage],cwd=ROOT,env=env,check=True)
