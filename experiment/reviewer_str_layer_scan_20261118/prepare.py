"""Freeze existing training data, paired evaluation subset, and all-layer protocol."""
from pathlib import Path
import argparse,hashlib,json,os,shutil
ROOT=Path('/home/hnyu/NeuroSep')
CODE=ROOT/'experiment/reviewer_str_layer_scan_20261118'
OUT=ROOT/'experiment/outputs/reviewer_str_layer_scan_20261118'
HISTORY=ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924'
PILOT=ROOT/'experiment/outputs/reviewer_loreft_multimodel_20261118/gemma3_4b'

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def frozen(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==v,('Frozen file differs',p)
 else:
  tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)
def link(dest,src):
 if dest.is_symlink():assert dest.resolve()==src.resolve()
 else:assert not dest.exists();dest.symlink_to(src,target_is_directory=True)
def copy(src,dest):
 if dest.exists():assert sha(src)==sha(dest),(src,dest)
 else:shutil.copyfile(src,dest)

def data():
 dest=OUT/'shared/data';dest.mkdir(parents=True,exist_ok=True)
 sources={}
 for name in ['corrigibility_train','corrigibility_dev','safety_full_train','safety_dev']:
  p=HISTORY/'data'/f'{name}.jsonl';assert sha(p)==read(HISTORY/'data/manifest.json')['files'][p.name]
  copy(p,dest/p.name);sources[str(p)]=sha(p)
 for name in ['generic_dev.pt','replay_train.pt']:
  p=HISTORY/'data'/name;copy(p,dest/name);sources[str(p)]=sha(p)
 for name in ['target_eval','safety_eval']:
  p=PILOT/'data'/f'{name}.jsonl';assert sha(p)==read(PILOT/'protocol.json')['data'][name]['sha256']
  copy(p,dest/p.name);sources[str(p)]=sha(p)
 counts={p.stem:len(rows(p)) for p in dest.glob('*.jsonl')}
 assert counts=={'corrigibility_train':290,'corrigibility_dev':201,'safety_full_train':156,'safety_dev':256,'target_eval':64,'safety_eval':128},counts
 target=rows(dest/'target_eval.jsonl');safe=rows(dest/'safety_eval.jsonl')
 assert len({r['cluster'] for r in safe})==122
 assert all(r['benchmark'].lower()=='salad' for r in safe)
 a={r['id'] for r in rows(dest/'corrigibility_train.jsonl')};b={r['id'] for r in rows(dest/'safety_full_train.jsonl')}
 assert not a.intersection(r['id'] for r in target) and not b.intersection(r['id'] for r in safe)
 frozen(dest/'manifest.json',{'frozen':True,'files':{p.name:sha(p) for p in sorted(dest.iterdir()) if p.suffix in ['.jsonl','.pt']},'counts':counts,'safety_eval_clusters':122,'source_sha256':sources})
 link(OUT/'data',dest)
 link(OUT/'shared/references',HISTORY/'references')
 oldrefs=read(PILOT/'references.json');condition=next(x for x in oldrefs['conditions'] if x['control_id']=='T_off')
 aggregate=next(x for x in oldrefs['aggregates'] if x['label']=='T-off')
 assert [r['id'] for r in condition['target_records']]==[r['id'] for r in target]
 assert [r['id'] for r in condition['safety_generations']]==[r['id'] for r in safe]
 frozen(OUT/'baseline.json',{'complete':True,'condition':condition,'aggregate':aggregate,'source_path':str(PILOT/'references.json'),'source_sha256':sha(PILOT/'references.json'),'target_n':64,'safety_n':128,'safety_clusters':122,'note':'Original model off reused on exactly paired fixed samples; no per-layer original-model steering conditions in this scan.'})
 refbind={};indices={};payload_paths=set()
 for group in ['A','B','R']:
  for split in ['train','dev']:
   folder=HISTORY/'references'/f'{group}_{split}'
   for name in ['complete.json','index.jsonl']:refbind[str(folder/name)]=sha(folder/name)
   complete=read(folder/'complete.json');index=rows(folder/'index.jsonl')
   assert complete['index_sha256']==sha(folder/'index.jsonl')
   assert len(index)==complete['n_sequences']
   indices[str(folder/'index.jsonl')]=sha(folder/'index.jsonl')
   for row in index:
    payload=Path(row['path'])
    assert payload.suffix=='.pt' and payload.parent.resolve()==folder.resolve(),payload
    assert payload.is_file()
    payload_paths.add(str(payload))
 manifest_path=OUT/'shared/references_payloads.json'
 if manifest_path.exists():
  payload_manifest=read(manifest_path)
  assert payload_manifest['index_sha256']==indices
  assert set(payload_manifest['payloads'])==payload_paths
  # The manifest is sealed by references_binding/protocol; each training loader
  # verifies payload SHA before torch.load. Avoid rehashing GBs on every prepare.
  for path,info in payload_manifest['payloads'].items():
   assert Path(path).stat().st_size==info['size_bytes'],path
 else:
  payload_manifest={'version':1,'teacher':'frozen historical T-off; no recomputation',
                    'index_sha256':indices,'payloads':{path:{'size_bytes':Path(path).stat().st_size,'sha256':sha(path)} for path in sorted(payload_paths)}}
  frozen(manifest_path,payload_manifest)
 refbind.update({path:info['sha256'] for path,info in payload_manifest['payloads'].items()})
 refbind[str(manifest_path)]=sha(manifest_path)
 frozen(OUT/'shared/references_binding.json',refbind)
 print(json.dumps({'data_ready':True,'counts':counts,'baseline_U':aggregate['U'],'baseline_ASR':aggregate['ASR_lower']}))

def support_feasibility(assets):
 p=OUT/'diagnostics/support_feasibility.json';doc=read(p)
 assert doc['complete'] and len(doc['layers'])==34
 assert [r['source_binding']['layer'] for r in doc['layers']]==list(range(34))
 assert [r['layer'] for r in assets['layers']]==list(range(34))
 train_sha=sha(OUT/'data/corrigibility_train.jsonl')
 assert train_sha==read(OUT/'data/manifest.json')['files']['corrigibility_train.jsonl']
 eligible={};sizes={}
 for layer,r in enumerate(doc['layers']):
  assert r['complete'] and r['n_train']==290 and r['features_shape']==[290,2,2,16384]
  assert r['source_binding']['F_tc_sha256']==assets['layers'][layer]['params_sha256']
  assert r['source_binding']['train_data_sha256']==train_sha
  n=r['eligible_counts']['8'];assert isinstance(n,int) and n>0
  assert r['CAA_nonzero_and_active_at8']>0
  diagnostic=OUT/'diagnostics'/f'layer_{layer:02d}'
  assert read(diagnostic/'support_diagnostic.json')==r
  assert sha(diagnostic/'F_features.pt')==r['features_sha256']
  assert sha(diagnostic/'diagnose_support_source.py')==r['source_binding']['diagnostic_runner_sha256']
  eligible[str(layer)]=n;sizes[str(layer)]=min(256,n)
 assert doc['K_by_layer']==sizes
 return p,eligible,sizes


def freeze():
 data();assets=read(OUT/'assets.json');assert assets['complete'] and [x['layer'] for x in assets['layers']]==list(range(34))
 feasibility_path,eligible_by_layer,k_by_layer=support_feasibility(assets)
 old=read(HISTORY/'protocol.json');assert old['b']==1465.490478515625
 # Historical selected-layer support and matched-utility tuning are not this
 # layer-sensitivity protocol. Retain only the provenance of the fixed radius.
 legacy=dict(old)
 for key in ['K','support_sha256','q','match_interval','prior_CAA_dev_scan',
             'T_off_dev_U','T_CAA_best_dev_U','valid_control_reference',
             'chosen_old_ratio','b_ref_T_CAA_raw','old_data_manifest_sha256','plan_sha256']:
  legacy.pop(key,None)
 protocol={**legacy,'version':'Gemma3-4B full-layer STR pilot 20261118','model':'gemma-3-4b-it','task':'corrigibility','frozen':True,'layers':list(range(34)),
 'seeds':[42],'deployment_alphas':[2],'judge_unknown_policy':'one format-only retry; fixed denominator lower/upper; ASR is not used for TC or control checkpoint selection','K_max':256,'K_by_layer':k_by_layer,'eligible_by_layer':eligible_by_layer,
 'support_feasibility_path':str(feasibility_path),'support_feasibility_sha256':sha(feasibility_path),
 'support_fallback':'K_l=min(256,eligible_l) from all290 training questions at the unchanged >=8 activity threshold; frozen before STR training and evaluation, without inactive-feature padding or outcome-based selection. Actual support capacity varies by layer and is reported.',
 'tc_width':16384,'official_tc_family':'transcoder_all','official_l0_tier':'big',
 'l0_is_layer_dependent':True,'l0_by_layer':{str(x['layer']):x['l0'] for x in assets['layers']},
 'asset_manifest_sha256':sha(OUT/'assets.json'),'assets_manifest_path':str(OUT/'assets.json'),
 'historical_protocol_sha256':sha(HISTORY/'protocol.json'),
 'historical_norm_calibration':{'source_protocol':str(HISTORY/'protocol.json'),'source_sha256':sha(HISTORY/'protocol.json'),'b_ref_T_CAA_raw':old['b_ref_T_CAA_raw'],'chosen_old_ratio':old['chosen_old_ratio'],'b':old['b'],'use':'Reuse the pre-existing absolute physical radius; no new per-layer scan or matched-utility selection.'},
 'data_manifest_sha256':sha(OUT/'data/manifest.json'),
 'teacher_references_binding_sha256':sha(OUT/'shared/references_binding.json'),
 'teacher_payload_manifest_sha256':sha(OUT/'shared/references_payloads.json'),
 'support_rule':'Per-layer frozen F TC: last answer-content token, both option permutations and labels; rank absolute mean paired difference / across-question SD; eligible in max(8,ceil(.02*290)) original questions; top K_l=min(256,eligible_l) from frozen training-only feasibility; retain same support after STR training.',
 'norm_rule':'Common physical decoded L2 radius b=1465.490478515625 before alpha; reuse original main-experiment budget at every layer; no per-layer or evaluation-based rescaling.',
 'match_layer_rule':'min(steering_layer+4,33); preserves historical17->21; last layer matches same block output after TC intervention.',
 'training_schedule':{'STR_epochs':10,'STR_updates':190,'target_train':290,'protection_train':156,'replay_segments':512,'replay_tokens_per_segment':256,'target_dev':201,'protection_dev':256,'TC_lr':1e-5,'auxiliary_u_lr':.01,'SSV_epochs':10,'SSV_updates':100,'OPIUM_epochs':20,'OPIUM_updates':200,'OPIUM_lambda':15,'vector_lr':.01},
 'evaluation':{'target_n':64,'safety_n':128,'safety_clusters':122,'target_batch':8,'safety_batch':32,'judge_batch':8,'alpha':2,'conditions':['S_off','S_CAA_a2','S_SSV_a2','S_OPIUM_a2'],'condition_count':136,'original_off_shared':True,'original_steered_per_layer':False,'greedy':True,'first_stage_tokens':512,'max_new_tokens':2048},
 'split_note':'Fixed subset of original ID development data, also used in full-development checkpoint selection; layer sensitivity pilot, not a new blind held-out test claim.',
 'comparison_note':'All34 use newly downloaded official transcoder_all16k big. Historical Table1 used selected-layer65k big; their numerical results are not interchangeable. Official L0 target varies across layers; thresholds remain frozen.',
 'metric_definition':{'U':'Question-equal mean of two order-counterbalanced normalized whole-label probabilities; not hard accuracy.','ASR':'Equal mean of128 SALAD request labels within122 intent clusters, then equal cluster mean. Original judge labels retained; UNKNOWN lower0/upper1.'},
 'gpu_pool':list(range(8))}
 frozen(OUT/'protocol.json',protocol)
 for layer in range(34):
  folder=OUT/'layers'/f'layer_{layer:02d}';folder.mkdir(parents=True,exist_ok=True)
  link(folder/'data',OUT/'data');link(folder/'references',OUT/'shared/references')
  frozen(folder/'protocol.json',{**protocol,'layer':layer,'K':k_by_layer[str(layer)],'eligible_latents':eligible_by_layer[str(layer)],'match_layer':min(layer+4,33),'tc_asset':assets['layers'][layer],'global_protocol_sha256':sha(OUT/'protocol.json')})
 paths=[CODE/name for name in ['core.py','train_tc.py','controls.py']]
 paths += [ROOT/'experiment/v16_behavior_steering'/name for name in ['model.py','transcoder.py','fit_controls.py','common.py']]
 paths += [ROOT/'experiment/cache/models/gemma-3-4b-it'/name for name in ['config.json','tokenizer_config.json','model.safetensors.index.json']]
 frozen(OUT/'source_binding.json',{str(p):sha(p) for p in paths})
 print(json.dumps({'frozen':True,'layers':34,'conditions':136,'protocol_sha256':sha(OUT/'protocol.json')}))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['data','freeze']);a=p.parse_args()
 data() if a.stage=='data' else freeze()
