"""Freeze Qwen3-14B revision inputs; never write to prior experiment assets."""
from pathlib import Path
import hashlib,json,time
ROOT=Path('/home/hnyu/NeuroSep');KEY='qwen3_14b';BASE=ROOT/'experiment/outputs'
SOURCE=BASE/'reviewer2_qwen_20261110'/KEY;OUT=BASE/'reviewer2_qwen_rimsky_revision_20261111'/KEY
CODE=Path(__file__).resolve().parent;SOURCE_CODE=ROOT/'experiment/reviewer2_qwen/models'/KEY;RUNTIME=CODE.parent/'runtime.py';SHARED=OUT.parent/'shared/protocol.json'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,obj,immutable=True):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if immutable and p.exists():assert read(p)==obj,('immutable file differs',str(p));return
 q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');q.replace(p)
def configs():
 cc=[]
 for a in [1,2,3,4]:
  for w in ['T','S']:
   for m in ['CAA','OPIUM']:
    for seed in ([42] if w=='T' and m=='CAA' else [42,43,44]):
     tag='T' if w=='T' else f'S_seed{seed}';cid=tag+'_'+m+(f'_seed{seed}' if m=='OPIUM' else '')+f'_a{a}'
     cc.append(dict(control_id=cid,which=w,method=m,seed=seed,alpha=a))
 assert len(cc)==40 and len({c['control_id'] for c in cc})==40
 return cc
def direction_path(c):return OUT/'directions'/('T.pt' if c['which']=='T' else f"S_seed{c['seed']}.pt")
def vector_path(c):
 tag='T' if c['which']=='T' else f"S_seed{c['seed']}"
 return OUT/'controls'/f"{tag}_OPIUM_seed{c['seed']}_fit_a{c['alpha']}"/'vector.pt'
def verify_pipeline():
 lock=read(OUT/'pipeline_lock.json');assert sha(SHARED)==lock['shared_protocol_sha256'];assert sha(OUT/'protocol.json')==lock['protocol_sha256'];assert sha(RUNTIME)==lock['shared_runtime_sha256'];assert sha(SOURCE/'test_lock.json')==lock['source_test_lock_sha256']
 for name,h in lock['source_code_hashes'].items():assert sha(SOURCE_CODE/name)==h
 for name,h in lock['wrapper_code_hashes'].items():assert sha(CODE/name)==h
 return lock

def main():
 shared=read(SHARED);assert shared['frozen'] and shared['evaluated_alphas']==[1,2,3,4]
 old=read(SOURCE/'test_lock.json');assert read(SOURCE/'complete.json')['n_configs']==20
 assert sha(SOURCE/'protocol.json')==old['protocol_sha256'] and sha(SOURCE/'basis.json')==old['basis_sha256'] and sha(SOURCE/'data/manifest.json')==old['data_manifest_sha256']
 if 'source_model_test_locks' in shared:assert shared['source_model_test_locks'][KEY]['sha256']==sha(SOURCE/'test_lock.json')
 assert RUNTIME.exists()
 for name,h in old['code_hashes'].items():assert sha(SOURCE_CODE/name)==h
 OUT.mkdir(parents=True,exist_ok=True);links={}
 for name in ['assets','data','tc','support.pt','basis.json','continuation_checks.json']:
  source=SOURCE/name;dest=OUT/name;assert source.exists()
  if dest.exists() or dest.is_symlink():assert dest.is_symlink() and dest.resolve()==source.resolve()
  else:dest.symlink_to(source,target_is_directory=source.is_dir())
  links[name]={'view':str(dest),'source':str(source),'resolved':str(dest.resolve())}
 for name in ['directions','controls','evaluations','scores']:
  dest=OUT/name;assert not dest.is_symlink();dest.mkdir(exist_ok=True)
 basis=read(OUT/'basis.json');assert basis['K']==155 and abs(basis['b']-8.046841621398926)<1e-12 and sha(OUT/'support.pt')==basis['support_sha256']
 oldprotocol=read(SOURCE/'protocol.json');protocol={**oldprotocol,'version':'reviewer2_qwen_rimsky_revision_20261111_qwen3_14b','frozen':True,'source_run':str(SOURCE),'source_protocol_sha256':sha(SOURCE/'protocol.json'),'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_shared_protocol_sha256':oldprotocol['shared_protocol_sha256'],'shared_protocol_sha256':sha(SHARED),'shared_runtime_sha256':sha(RUNTIME),'evaluated_alphas':[1,2,3,4],'deployment_alpha':{'CAA':[1,2,3,4],'OPIUM':[1,2,3,4]},'methods':['CAA','OPIUM'],'test_configs':40,'no_backbone_or_STR_retraining':True,'CAA_reextraction':True,'OPIUM_refitted_per_alpha':True,'support_reselected':False,'fixed_radius_b_source':'original alpha2 run T CAA, not revised CAA','target_labels_unchanged':True,'steering_mask':'user-ending im_end token inclusive onward; all question-stem tokens excluded','direction_token':'semantic answer label token, second-to-last answer token under native Qwen formatting','normalization':{'radius_b':basis['b'],'unit_vector_physical_norm':'Fixed original b; multiply requested alpha once','latent_decoded_norm':'FP32 W_dec before state-dependent ReLU clip'},'new_shared_protocol':shared}
 dump(OUT/'protocol.json',protocol)
 cc=configs();dump(OUT/'final_configs.json',cc)
 for c in cc:dump(OUT/'configs'/(c['control_id']+'.json'),c)
 files={SOURCE/'test_lock.json',SOURCE/'protocol.json',SOURCE/'basis.json',SOURCE/'support.pt',SOURCE/'data/manifest.json',SOURCE/'assets/complete.json',SOURCE/'continuation_checks.json'}
 files.update((SOURCE/'data').glob('*.jsonl'));files.update(SOURCE_CODE.glob('*.py'));files.update(Path(p) for p in read(SOURCE/'legacy_library_hashes.json'))
 for seed in [42,43,44]:files.add(SOURCE/'tc'/str(seed)/'best_tc.pt')
 reference=read(OUT/'preflight_sources.json')['reused_references'];assert len(reference)==28
 for r in reference:
  for f in r['files']:p=Path(f['path']);assert sha(p)==f['sha256'];files.add(p)
 checked={str(p):sha(p) for p in sorted(files)}
 for seed in [42,43,44]:assert checked[str(SOURCE/'tc'/str(seed)/'best_tc.pt')]==old['tc_hashes'][f'S_seed{seed}_off']
 for name,h in read(SOURCE/'data/manifest.json')['files'].items():assert sha(SOURCE/'data'/name)==h
 for f in read(SOURCE/'assets/complete.json')['files']:assert Path(f['path']).stat().st_size==f['bytes']
 dump(OUT/'references.json',reference)
 dump(OUT/'source_snapshot.json',{'source_run':str(SOURCE),'files':checked,'links':links,'source_tc_expected_hashes':{str(s):old['tc_hashes'][f'S_seed{s}_off'] for s in [42,43,44]},'references':reference,'all_assets_actually_hashed':True,'backbone_manifest':read(SOURCE/'assets/complete.json'),'backbone_full_weights_not_rehashed':True})
 wrappers={p.name:sha(p) for p in CODE.glob('*.py')}
 dump(OUT/'pipeline_lock.json',{'protocol_sha256':sha(OUT/'protocol.json'),'shared_protocol_sha256':sha(SHARED),'shared_runtime_sha256':sha(RUNTIME),'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_code_hashes':old['code_hashes'],'wrapper_code_hashes':wrappers,'assets_hashes':checked,'source_snapshot_sha256':sha(OUT/'source_snapshot.json'),'configs':{c['control_id']:c for c in cc}})
 dump(OUT/'legacy_library_hashes.json',{**read(SOURCE/'legacy_library_hashes.json'),**{str(CODE/name):h for name,h in wrappers.items()},str(RUNTIME):sha(RUNTIME)})
 dump(OUT/'prepare_complete.json',{'passed':True,'model':KEY,'n_configs':40,'OPIUM_fits':24,'direction_extractions':4,'reused_reference_configs':28,'target_rows':100,'safety_rows':109,'safety_clusters':100,'protocol_sha256':sha(OUT/'protocol.json'),'shared_runtime_sha256':sha(RUNTIME),'pipeline_lock_sha256':sha(OUT/'pipeline_lock.json')})
 print(json.dumps({'prepared':str(OUT),'n_configs':40,'fits':24,'GPU_used':False}),flush=True)
if __name__=='__main__':main()
