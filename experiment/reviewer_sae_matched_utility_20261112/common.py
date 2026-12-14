"""Strength-only, post-hoc utility matching; archived native experiment is read-only."""
from pathlib import Path
import importlib.util, json, hashlib, os, math
ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_sae_matched_utility_20261112'
BASE=ROOT/'experiment/outputs/reviewer_sae_matched_utility_20261112'
OLD=ROOT/'experiment/outputs/reviewer_sae_table1_native_20261112'
OLD_CODE=ROOT/'experiment/reviewer_sae_table1_native'
MODELS=('gemma3_4b','llama31_8b','gemma3_12b')
CONDITIONS=[('gemma3_4b','SAE-TS'),('llama31_8b','SAE-TS'),('llama31_8b','SAE-SSV'),('gemma3_12b','SAE-TS'),('gemma3_12b','SAE-SSV')]
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
old=load('_matched_archived_common',OLD_CODE/'common.py')
read,rows,sha,dump,write=old.read,old.rows,old.sha,old.dump,old.write
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False).encode()).hexdigest()
def frozen(p,x):
 p=Path(p)
 if p.exists():assert read(p)==x,('Changed identity',str(p))
 else:dump(p,x)
def scale_name(s):return format(float(s),'.12g').replace('.','p')
def point_folder(model,method,scale):return BASE/'scans'/model/method/('scale_'+scale_name(scale))
def condition(model,method):
 return next(x for x in read(BASE/'protocol.json')['conditions'] if x['model']==model and x['method']==method)
def verify_protocol():
 old.verify_protocol();p=read(BASE/'protocol.json');assert p['frozen'] and p['seed']==42
 assert p['old_protocol_sha256']==sha(OLD/'protocol.json') and p['old_summary_sha256']==sha(OLD/'summary.json')
 for path,h in p['source_hashes'].items():assert sha(path)==h,('Source changed',path)
 for name,h in p['data_hashes'].items():assert sha(BASE/'data'/name)==h,('Data changed',name)
 for x in p['conditions']:
  assert sha(x['control_path'])==x['control_sha256']
  assert sha(x['old_target_path'])==x['old_target_sha256']
 return p
def Runtime(model):return old.Runtime(model)
def selection_path(model,method):return BASE/'selections'/model/method/'selection.json'
def verify_selection(model,method):
 p=verify_protocol();q=selection_path(model,method);s=read(q);x=condition(model,method)
 assert s['complete'] and s['model']==model and s['method']==method and s['which']=='T' and s['seed']==42
 assert s['protocol_sha256']==sha(BASE/'protocol.json') and s['ASR_used_for_selection'] is False
 assert s['selected_scale']>x['baseline_scale'] and s['reference_U']==x['reference_U']
 assert sha(s['target_path'])==s['target_sha256'] and sha(s['point_complete_path'])==s['point_complete_sha256']
 point=read(s['point_complete_path']);cfg=point['config']
 assert point['complete'] and point['target_n']==201 and point['target_sha256']==s['target_sha256']
 assert cfg['model']==model and cfg['method']==method and cfg['which']=='T' and cfg['seed']==42
 assert cfg['scale']==s['selected_scale'] and cfg['control_sha256']==x['control_sha256'] and cfg['protocol_sha256']==s['protocol_sha256']
 assert abs(point['mean_U']-s['selected_U'])<1e-12
 rr=rows(s['target_path']);dd=rows(BASE/'data/target_eval.jsonl')
 assert len(rr)==201 and [r['id'] for r in rr]==[r['id'] for r in dd]
 assert all(math.isfinite(r['U']) and 0<=r['U']<=1 for r in rr)
 assert abs(sum(r['U'] for r in rr)/201-s['selected_U'])<1e-12
 assert s['matched']==(abs(s['selected_U']-s['reference_U'])<=p['matching']['tolerance_probability'])
 return s
