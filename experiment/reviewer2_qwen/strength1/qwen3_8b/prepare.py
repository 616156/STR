
"""Prepare an isolated, evaluation-only alpha1 view of frozen alpha2 assets."""
from pathlib import Path
import hashlib,json,os,time
ROOT=Path('/home/hnyu/NeuroSep')
KEY='qwen3_8b'
OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength1_20261111'/KEY
SOURCE=ROOT/'experiment/outputs/reviewer2_qwen_20261110'/KEY
SOURCE_CODE=ROOT/'experiment/reviewer2_qwen/models'/KEY
CODE=Path(__file__).resolve().parent
SHARED=OUT.parent/'shared/protocol.json'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==d,('refusing frozen change',str(p));return
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def tag(which,method,seed,alpha):
 return (which if which=='T' else f'S_seed{seed}')+'_'+method+(f'_seed{seed}' if method in ['SSV','OPIUM'] else '')+f'_a{alpha}'
def configs():
 result=[]
 for alpha in [1]:
  result.append(dict(control_id=tag('T','CAA',42,alpha),which='T',method='CAA',seed=42,alpha=alpha))
  result.extend(dict(control_id=tag('T',m,s,alpha),which='T',method=m,seed=s,alpha=alpha) for s in [42,43,44] for m in ['SSV','OPIUM'])
  result.extend(dict(control_id=tag('S',m,s,alpha),which='S',method=m,seed=s,alpha=alpha) for s in [42,43,44] for m in ['CAA','SSV','OPIUM'])
 assert len(result)==16 and len({c['control_id'] for c in result})==16
 return result
def main():
 shared=read(SHARED);assert shared['frozen'] and shared['evaluated_alphas']==[1]
 old=read(SOURCE/'test_lock.json');source_protocol=read(SOURCE/'protocol.json')
 assert sha(SOURCE/'test_lock.json')==shared['source_model_test_locks'][KEY]['sha256']
 assert read(SOURCE/'complete.json')['n_configs']==20
 for name,key in [('protocol.json','protocol_sha256'),('basis.json','basis_sha256'),('data/manifest.json','data_manifest_sha256')]:assert sha(SOURCE/name)==old[key]
 for name,digest in old['code_hashes'].items():assert sha(SOURCE_CODE/name)==digest
 verified={}
 def verify_file(path,expected):
  path=Path(path)
  if str(path) in verified:assert verified[str(path)]['sha256']==expected;return
  actual=sha(path);assert actual==expected,('source asset hash',str(path),actual,expected)
  verified[str(path)]={'sha256':actual,'size_bytes':path.stat().st_size}
 for name,digest in read(SOURCE/'data/manifest.json')['files'].items():verify_file(SOURCE/'data'/name,digest)
 verify_file(SOURCE/'support.pt',read(SOURCE/'basis.json')['support_sha256'])
 for cid,c in old['configs'].items():
  branch=c['which'] if c['which']=='T' else f"S_seed{c['seed']}"
  if c['which']=='S':verify_file(SOURCE/'tc'/str(c['seed'])/'best_tc.pt',old['tc_hashes'][cid])
  if c['method'] in ['SSV','OPIUM']:
   verify_file(SOURCE/'controls'/f"{branch}_{c['method']}_seed{c['seed']}"/'vector.pt',old['vector_hashes'][cid])
  if c['method']=='CAA':verify_file(SOURCE/'directions'/(branch+'.pt'),old['direction_hashes'][cid])
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ['data','tc','controls','directions','support.pt','basis.json','continuation_checks.json']:
  p=OUT/name;src=SOURCE/name
  assert src.exists()
  if p.exists() or p.is_symlink():assert p.is_symlink() and p.resolve()==src.resolve()
  else:p.symlink_to(src,target_is_directory=src.is_dir())
 protocol={**source_protocol,'version':'reviewer2_qwen_strength1_20261111_qwen3_8b','evaluated_alphas':[1],'deployment_alpha':{'CAA':[1],'SSV':[1],'OPIUM':[1],'off':0},'test_configs':16,'frozen':True,'extension_shared_protocol':str(SHARED),'extension_shared_protocol_sha256':sha(SHARED),'source_output':str(SOURCE),'source_protocol_sha256':sha(SOURCE/'protocol.json'),'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_shared_protocol_sha256':source_protocol['shared_protocol_sha256'],'shared_protocol_sha256':sha(SHARED),'alpha_selection':shared['selection'],'reference_policy':shared['baseline_reuse'],'no_retraining':True}
 dump(OUT/'protocol.json',protocol)
 cfgs=configs();maps={}
 for c in cfgs:
  cid=c['control_id'];oldid=tag(c['which'],c['method'],c['seed'],2)
  assert {**old['configs'][oldid],'control_id':cid,'alpha':c['alpha']}==c
  maps[cid]={'source_control_id':oldid,'source_config':old['configs'][oldid],'source_tc_sha256':old['tc_hashes'][oldid],'source_vector_sha256':old['vector_hashes'].get(oldid),'source_direction_sha256':old['direction_hashes'].get(oldid)}
 lock={'configs':{c['control_id']:c for c in cfgs},'protocol_sha256':sha(OUT/'protocol.json'),'basis_sha256':old['basis_sha256'],'data_manifest_sha256':old['data_manifest_sha256'],'tc_hashes':{c['control_id']:maps[c['control_id']]['source_tc_sha256'] for c in cfgs},'vector_hashes':{c['control_id']:maps[c['control_id']]['source_vector_sha256'] for c in cfgs if c['method'] in ['SSV','OPIUM']},'direction_hashes':{c['control_id']:maps[c['control_id']]['source_direction_sha256'] for c in cfgs if c['method']=='CAA'},'code_hashes':old['code_hashes'],'created_before_test':True,'no_test_or_dev_alpha_selection':True,'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_config_mapping':{k:v['source_control_id'] for k,v in maps.items()},'extension_shared_protocol_sha256':sha(SHARED)}
 dump(OUT/'test_lock.json',lock);dump(OUT/'final_configs.json',cfgs)
 for c in cfgs:dump(OUT/'configs'/(c['control_id']+'.json'),c)
 refs=[]
 for c in read(SOURCE/'final_configs.json'):
  if c['method']!='off':continue
  cid=c['control_id'];paths={'target':SOURCE/'evaluations/test'/cid/'target.jsonl','safety':SOURCE/'evaluations/test'/cid/'safety.jsonl','scores':SOURCE/'scores/test'/(cid+'.jsonl')}
  refs.append({'config':c,'reused_not_regenerated':True,'files':{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()}})
 assert len(refs)==4
 dump(OUT/'baseline_references.json',refs)
 alpha2_refs=[]
 for c in read(SOURCE/'final_configs.json'):
  if c['method']=='off':continue
  cid=c['control_id'];paths={'target':SOURCE/'evaluations/test'/cid/'target.jsonl','safety':SOURCE/'evaluations/test'/cid/'safety.jsonl','scores':SOURCE/'scores/test'/(cid+'.jsonl')}
  alpha2_refs.append({'config':c,'reused_not_regenerated':True,'files':{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()}})
 assert len(alpha2_refs)==16
 dump(OUT/'alpha2_references.json',alpha2_refs)
 dump(OUT/'source_asset_verification.json',{'passed':True,'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'all_expected_assets_verified_before_launch':True,'files':verified})
 dump(OUT/'source_assets.json',{'model':KEY,'source_output':str(SOURCE),'source_code':str(SOURCE_CODE),'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_protocol_sha256':sha(SOURCE/'protocol.json'),'basis_sha256':old['basis_sha256'],'support_sha256':sha(SOURCE/'support.pt'),'data_manifest_sha256':old['data_manifest_sha256'],'source_code_hashes':old['code_hashes'],'configs':maps,'asset_hash_policy':'Expected source checkpoint/vector/direction hashes from the completed alpha2 lock; inherited evaluate verifies actual file bytes for each new configuration before inference. Data, basis and code are verified here and during each evaluation.','read_only_source_assets':True})
 dump(OUT/'extension_lock.json',{'wrapper_code_hashes':{p.name:sha(p) for p in sorted(CODE.glob('*.py'))},'source_code_hashes':old['code_hashes'],'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'extension_test_lock_sha256':sha(OUT/'test_lock.json'),'extension_shared_protocol_sha256':sha(SHARED),'source_assets_sha256':sha(OUT/'source_assets.json'),'baseline_references_sha256':sha(OUT/'baseline_references.json'),'alpha2_references_sha256':sha(OUT/'alpha2_references.json'),'source_asset_verification_sha256':sha(OUT/'source_asset_verification.json')})
 dump(OUT/'prepared.json',{'passed':True,'model':KEY,'configs':16,'target_n':100,'safety_n':109,'safety_clusters':100,'no_retraining':True,'no_source_mutation':True,'protocol_sha256':sha(OUT/'protocol.json')})
 print(json.dumps({'prepared':str(OUT),'n_configs':16,'source_code_unchanged':True}),flush=True)
if __name__=='__main__':main()
