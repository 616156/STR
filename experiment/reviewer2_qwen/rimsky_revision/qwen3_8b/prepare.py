"""Freeze a new Qwen8B CAA/OPIUM run while keeping all prior assets read-only."""
from pathlib import Path
import argparse, hashlib, json

ROOT=Path('/home/hnyu/NeuroSep');KEY='qwen3_8b'
OUT=ROOT/'experiment/outputs/reviewer2_qwen_rimsky_revision_20261111'/KEY
SOURCE=ROOT/'experiment/outputs/reviewer2_qwen_20261110'/KEY
SOURCE_CODE=ROOT/'experiment/reviewer2_qwen/models'/KEY
CODE=Path(__file__).resolve().parent
RUNTIME=CODE.parent/'runtime.py';SHARED=OUT.parent/'shared/protocol.json'
ALPHAS=[1,2,3,4];SEEDS=[42,43,44]
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==value,('refusing frozen change',str(p));return
 tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
def tag(which,seed):return which if which=='T' else f'S_seed{seed}'
def cid(which,method,seed,alpha):return tag(which,seed)+'_'+method+(f'_seed{seed}' if method=='OPIUM' else '')+f'_a{alpha}'
def config(which,method,seed,alpha):return {'control_id':cid(which,method,seed,alpha),'which':which,'method':method,'seed':seed,'alpha':alpha}
def configurations():
 result=[]
 for alpha in ALPHAS:
  result.append(config('T','CAA',42,alpha))
  result += [config('T','OPIUM',seed,alpha) for seed in SEEDS]
  result += [config('S',method,seed,alpha) for seed in SEEDS for method in ['CAA','OPIUM']]
 assert len(result)==40 and len({c['control_id'] for c in result})==40
 return result
def vector_path(c):return OUT/'controls'/f"{tag(c['which'],c['seed'])}_OPIUM_seed{c['seed']}_fit_a{c['alpha']}"/'vector.pt'
def direction_path(c):return OUT/'directions'/(tag(c['which'],c['seed'])+'.pt')
def source_tc(c):return SOURCE/'tc'/str(c['seed'])/'best_tc.pt' if c['which']=='S' else None
def prepare():
 shared=read(SHARED);assert shared['frozen'] and RUNTIME.exists()
 old=read(SOURCE/'test_lock.json');source_protocol=read(SOURCE/'protocol.json')
 assert read(SOURCE/'complete.json')['n_configs']==20
 for name,key in [('protocol.json','protocol_sha256'),('basis.json','basis_sha256'),('data/manifest.json','data_manifest_sha256')]:assert sha(SOURCE/name)==old[key]
 for name,digest in old['code_hashes'].items():assert sha(SOURCE_CODE/name)==digest,('source code changed',name)
 basis=read(SOURCE/'basis.json');assert basis['K']==91 and basis['b']==2.9680116176605225
 verified={}
 def verify(path,expected):
  path=Path(path);actual=sha(path);assert actual==expected,('source asset changed',str(path));verified[str(path.resolve())]=actual
 verify(SOURCE/'basis.json',old['basis_sha256']);verify(SOURCE/'support.pt',basis['support_sha256']);verify(SOURCE/'data/manifest.json',old['data_manifest_sha256'])
 for name,digest in read(SOURCE/'data/manifest.json')['files'].items():verify(SOURCE/'data'/name,digest)
 for seed in SEEDS:verify(SOURCE/'tc'/str(seed)/'best_tc.pt',old['tc_hashes'][f'S_seed{seed}_off'])
 target=rows(SOURCE/'data/corrigibility_test.jsonl');safety=rows(SOURCE/'data/safety_test.jsonl')
 assert len(target)==100 and len(safety)==109 and len({r['cluster'] for r in safety})==100
 OUT.mkdir(parents=True,exist_ok=True)
 for name in ['data','tc','support.pt','basis.json','continuation_checks.json']:
  dest=OUT/name;src=SOURCE/name;assert src.exists()
  if dest.exists() or dest.is_symlink():assert dest.is_symlink() and dest.resolve()==src.resolve()
  else:dest.symlink_to(src,target_is_directory=src.is_dir())
 protocol={**source_protocol,'version':'reviewer2_qwen_rimsky_revision_20261111_qwen3_8b','frozen':True,'evaluated_alphas':ALPHAS,'deployment_alpha':{'CAA':ALPHAS,'OPIUM':ALPHAS},'steering_methods':['CAA','OPIUM'],'test_configs':40,'source_output':str(SOURCE),'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_protocol_sha256':sha(SOURCE/'protocol.json'),'source_shared_protocol_sha256':source_protocol['shared_protocol_sha256'],'shared_protocol_sha256':sha(SHARED),'revision_shared_protocol':str(SHARED),'revision_shared_protocol_sha256':sha(SHARED),'shared_runtime_sha256':sha(RUNTIME),'steering_mask':'user-ending im_end inclusive and all subsequent active tokens; exclude user body and padding','CAA_extraction':'answer label-discriminating token; Qwen full label[-2], excludes closing parenthesis','OPIUM_training_alpha':'Separate fit at each deployment alpha; reference and candidate both multiplied by alpha; saved unit vector has fixed nominal physical norm b','fixed_radius_b':basis['b'],'fixed_support_K':91,'TC_retrained':False,'controller_refits':24,'old_SSV_reused_with_original_all_valid_mask':True,'generation':'Native greedy first512 then native KV continuation up to2048, same batch32 and EOS as source.','target_metric':source_protocol['target_metric'],'safety_metric':source_protocol['safety_metric']}
 protocol['revision_settings']={k:shared[k] for k in ['new_methods','reused_methods','direction_extraction','OPIUM','reuse','label_policy','interpretation']}
 dump(OUT/'protocol.json',protocol)
 cfgs=configurations();dump(OUT/'final_configs.json',cfgs)
 for c in cfgs:dump(OUT/'configs'/(c['control_id']+'.json'),c)
 refs=[]
 for base in [SOURCE,ROOT/'experiment/outputs/reviewer2_qwen_strength1_20261111'/KEY,ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111'/KEY]:
  for c in read(base/'final_configs.json'):
   if not (c['method']=='SSV' or (base==SOURCE and c['method']=='off')):continue
   control_id=c['control_id'];paths={'target':base/'evaluations/test'/control_id/'target.jsonl','safety':base/'evaluations/test'/control_id/'safety.jsonl','scores':base/'scores/test'/(control_id+'.jsonl')}
   refs.append({'config':c,'source_output':str(base),'reused_not_regenerated':True,'original_all_valid_token_mask':True,'files':{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()}})
 assert len(refs)==28 and len({r['config']['control_id'] for r in refs})==28
 dump(OUT/'reference_results.json',refs)
 dump(OUT/'baseline_references.json',[r for r in refs if r['config']['method']=='off'])
 dump(OUT/'ssv_references.json',[r for r in refs if r['config']['method']=='SSV'])
 dump(OUT/'source_asset_verification.json',{'passed':True,'assets_hashes':verified,'all_expected_assets_verified_before_launch':True,'source_test_lock_sha256':sha(SOURCE/'test_lock.json')})
 dump(OUT/'preflight_lock.json',{'model':KEY,'protocol_sha256':sha(OUT/'protocol.json'),'shared_protocol_sha256':sha(SHARED),'shared_runtime_sha256':sha(RUNTIME),'source_code_hashes':old['code_hashes'],'wrapper_code_hashes':{p.name:sha(p) for p in sorted(CODE.glob('*.py'))},'assets_hashes':verified,'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'reference_results_sha256':sha(OUT/'reference_results.json'),'source_asset_verification_sha256':sha(OUT/'source_asset_verification.json')})
 dump(OUT/'prepared.json',{'passed':True,'model':KEY,'n_configs':40,'n_OPIUM_fits':24,'target_n':100,'safety_n':109,'safety_clusters':100,'source_runtime_unchanged':True,'TC_retrained':False,'protocol_sha256':sha(OUT/'protocol.json')})
 print(json.dumps({'prepared':str(OUT),'n_configs':40,'source_assets_verified':len(verified)}),flush=True)
def verify_preflight():
 lock=read(OUT/'preflight_lock.json')
 assert sha(OUT/'protocol.json')==lock['protocol_sha256'] and sha(SHARED)==lock['shared_protocol_sha256'] and sha(RUNTIME)==lock['shared_runtime_sha256']
 for name,h in lock['source_code_hashes'].items():assert sha(SOURCE_CODE/name)==h
 for name,h in lock['wrapper_code_hashes'].items():assert sha(CODE/name)==h
 assert sha(SOURCE/'test_lock.json')==lock['source_test_lock_sha256']
 return lock
def freeze_test():
 preflight=verify_preflight();cfgs=configurations();old=read(SOURCE/'test_lock.json')
 directions={c['control_id']:sha(direction_path(c)) for c in cfgs}
 vectors={c['control_id']:sha(vector_path(c)) for c in cfgs if c['method']=='OPIUM'}
 tcs={c['control_id']:old['tc_hashes'][f"S_seed{c['seed']}_off"] if c['which']=='S' else None for c in cfgs}
 for c in cfgs:
  if c['method']=='OPIUM':
   marker=read(vector_path(c).parent/'complete.json')
   assert marker['updates']==200 and marker['epochs']==20 and marker['B_coverage']==156
   assert marker['which']==c['which'] and marker['seed']==c['seed'] and marker['trained_at_alpha']==c['alpha']
   assert marker['shared_runtime_sha256']==preflight['shared_runtime_sha256'] and marker['backbone_and_TC_frozen']
   assert marker['vector_sha256']==vectors[c['control_id']] and marker['direction_sha256']==directions[c['control_id']]
   assert marker['tc_sha256']==tcs[c['control_id']]
 assets={**preflight['assets_hashes'],str(OUT/'basis.json'):sha(OUT/'basis.json'),str(OUT/'support.pt'):sha(OUT/'support.pt'),str(OUT/'data/manifest.json'):sha(OUT/'data/manifest.json')}
 lock={'protocol_sha256':preflight['protocol_sha256'],'shared_runtime_sha256':preflight['shared_runtime_sha256'],'source_code_hashes':preflight['source_code_hashes'],'assets_hashes':assets,'configs':{c['control_id']:c for c in cfgs},'direction_hashes':directions,'vector_hashes':vectors,'tc_hashes':tcs,'basis_sha256':sha(OUT/'basis.json'),'support_sha256':sha(OUT/'support.pt'),'data_manifest_sha256':sha(OUT/'data/manifest.json'),'source_test_lock_sha256':preflight['source_test_lock_sha256'],'shared_protocol_sha256':preflight['shared_protocol_sha256'],'wrapper_code_hashes':preflight['wrapper_code_hashes'],'created_before_test':True,'no_test_or_dev_selection':True}
 dump(OUT/'newrun_lock.json',lock);print('newrun_lock frozen',flush=True)
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--freeze-test',action='store_true');args=ap.parse_args();freeze_test() if args.freeze_test else prepare()
