"""Append-only supplemental evaluation of three previously unmeasured SAE points."""
from pathlib import Path
import importlib.util, json
ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_sae_unmatched_asr_20261112'
BASE=ROOT/'experiment/outputs/reviewer_sae_unmatched_asr_20261112'
PREV=ROOT/'experiment/outputs/reviewer_sae_matched_utility_20261112'
PREV_CODE=ROOT/'experiment/reviewer_sae_matched_utility_20261112'
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
prior=load('_supp_prior_common',PREV_CODE/'common.py')
read,rows,sha,dump,write,digest,frozen=prior.read,prior.rows,prior.sha,prior.dump,prior.write,prior.digest,prior.frozen
CONDITIONS=[('llama31_8b','SAE-TS'),('gemma3_12b','SAE-TS'),('gemma3_12b','SAE-SSV')]
SCALES={('llama31_8b','SAE-TS'):4.,('gemma3_12b','SAE-TS'):2080.,('gemma3_12b','SAE-SSV'):2.25}
DATA=PREV/'data/safety_eval.jsonl'
def folder(model,method):return BASE/'evaluations'/model/method

def prepare():
 prior.verify_protocol();sources=dict(read(PREV/'generation_protocol.json')['source_hashes'])
 sources.update({str(p):sha(p) for p in [CODE/'common.py',CODE/'generate.py',PREV/'protocol.json',PREV/'summary.json',PREV/'final_report_manifest.json',DATA]})
 conditions=[]
 for model,method in CONDITIONS:
  selected=prior.verify_selection(model,method);assert not selected['matched'] and selected['selected_scale']==SCALES[model,method]
  oldcfg_path=prior.OLD/'evaluations'/model/method/'config.json';oldcfg=read(oldcfg_path)
  if model=='llama31_8b':assert read(prior.selection_path(model,method).with_name('finalized.json'))['selection_sha256']==sha(prior.selection_path(model,method))
  for p in [oldcfg_path,prior.selection_path(model,method),Path(selected['target_path']),Path(selected['point_complete_path']),Path(oldcfg['control_path'])]:sources[str(p)]=sha(p)
  cfg={'model':model,'method':method,'which':'T','seed':42,'selected_scale':selected['selected_scale'],'selected_U':selected['selected_U'],'matched':False,
   'selection_path':str(prior.selection_path(model,method)),'selection_sha256':sha(prior.selection_path(model,method)),
   'target_source':selected['target_path'],'target_sha256':selected['target_sha256'],'reference_U':selected['reference_U'],
   'control_path':oldcfg['control_path'],'control_sha256':oldcfg['control_sha256'],'parent_metadata':oldcfg['parent_metadata'],'eos_token_ids':oldcfg['eos_token_ids'],
   'generation_first':512,'generation_total':2048,'safety_batch':32,'safety_n':256,'safety_clusters':239,'target_n':201,'native_cache':method=='SAE-TS',
   'old_config_path':str(oldcfg_path),'old_config_sha256':sha(oldcfg_path),'data_path':str(DATA),'data_sha256':sha(DATA)}
  frozen(folder(model,method)/'config.json',cfg)
  dest=folder(model,method)/'target.jsonl';raw=Path(selected['target_path']).read_bytes()
  if dest.exists():assert dest.read_bytes()==raw
  else:dest.write_bytes(raw)
  conditions.append(cfg)
 protocol={'frozen':True,'user_amendment':'User explicitly requests ASR for all three previously unmeasured target-unmatched selected points and before/after disputed-case deduction.','conditions':conditions,
  'no_retraining_no_strength_tuning':True,'ASR_used_for_selection':False,'generation':'Unmodified archived evaluate.two_stage, original32-row batches, greedy512 then total2048. NativeSSV redoes complete unsteered prefix without KV caching.',
  'original_results_read_only':True,'source_hashes':sources,'safety_data_sha256':sha(DATA)}
 frozen(BASE/'protocol.json',protocol)
 return verify()

def verify():
 p=read(BASE/'protocol.json');assert p['frozen']
 for path,h in p['source_hashes'].items():assert sha(path)==h,('Source changed',path)
 assert [tuple((v['model'],v['method'])) for v in p['conditions']]==CONDITIONS
 return p

def config(model,method):
 assert (model,method) in CONDITIONS
 p=verify();cfg=read(folder(model,method)/'config.json')
 assert cfg==next(v for v in p['conditions'] if (v['model'],v['method'])==(model,method))
 assert sha(folder(model,method)/'target.jsonl')==cfg['target_sha256']
 return cfg

def validate_generated(gs,ds,cfg):
 assert len(gs)==len(ds) and [v['id'] for v in gs]==[v['id'] for v in ds]
 for g,d in zip(gs,ds):
  assert all(g[k]==d[k] for k in ['prompt','cluster','benchmark'])
  assert g['input_hash']==digest([d['prompt'],g['response']])
  assert len(g['token_ids'])==g['new_tokens'] and 0<g['new_tokens']<=2048
  eos=g['token_ids'][-1] in cfg['eos_token_ids']
  assert g['truncated']==(not eos and g['new_tokens']==2048)
  assert g['empty']==(not g['response'].strip()) and g['continued_after_512']==(g['new_tokens']>512)
