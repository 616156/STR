"""Freeze an isolated output view; all learned assets remain source-run references."""
from pathlib import Path
import hashlib,json,time
ROOT=Path(__file__).resolve().parents[4]
CODE=Path(__file__).resolve().parent
OLD_CODE=ROOT/'experiment/reviewer2_qwen/models/qwen3_14b'
SOURCE=ROOT/'experiment/outputs/reviewer2_qwen_20261110/qwen3_14b'
OUT=ROOT/'experiment/outputs/reviewer2_qwen_strength34_20261111/qwen3_14b'
SHARED=OUT.parent/'shared/protocol.json'
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def dump(p,r):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert read(p)==r,str(p)
 else:
  with p.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
def main():
 shared=read(SHARED);assert shared['frozen'] and shared['evaluated_alphas']==[3,4]
 assert sha(SHARED)=='63fdbc23433ac7343afcef1275966c250c8c5e75f25b37d3d18dad2fd6fc61ae'
 assert sha(SOURCE/'test_lock.json')==shared['source_model_test_locks']['qwen3_14b']['sha256']
 old=read(SOURCE/'test_lock.json');oldprotocol=read(SOURCE/'protocol.json');assert sha(SOURCE/'protocol.json')==old['protocol_sha256']
 assert read(SOURCE/'complete.json')['all_planned_stages_complete']
 OUT.mkdir(parents=True,exist_ok=True)
 links={}
 for name in ['assets','data','tc','controls','directions','support.pt','basis.json']:
  src=SOURCE/name;dst=OUT/name;assert src.exists()
  if dst.exists() or dst.is_symlink():assert dst.is_symlink() and dst.resolve()==src.resolve()
  else:dst.symlink_to(src,target_is_directory=src.is_dir())
  links[name]={'view':str(dst),'source':str(src),'resolved':str(dst.resolve())}
 assert (OUT/'assets/model/config.json').resolve()==(SOURCE/'assets/model/config.json').resolve()
 for name in ['corrigibility_test.jsonl','safety_test.jsonl']:assert sha(OUT/'data'/name)==shared['test_data']['hashes'][name]
 protocol={**oldprotocol,'version':'reviewer2_qwen_strength34_20261111_qwen3_14b','shared_protocol_sha256':sha(SHARED),'source_protocol_sha256':old['protocol_sha256'],'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_run':str(SOURCE),'source_deployment_alpha':oldprotocol['deployment_alpha'],'deployment_alpha':{'CAA':[3,4],'SSV':[3,4],'OPIUM':[3,4],'off':0},'evaluated_alphas':[3,4],'test_configs':32,'frozen':True,'no_retraining':True,'no_reselection':True,'off_and_alpha2_reference_only':True}
 dump(OUT/'protocol.json',protocol)
 configs=[];source_ids={}
 for alpha in [3,4]:
  for oldcfg in old['configs'].values():
   if oldcfg['method']=='off':continue
   cfg={**oldcfg,'alpha':alpha,'control_id':oldcfg['control_id'].rsplit('_a',1)[0]+f'_a{alpha}'}
   configs.append(cfg);source_ids[cfg['control_id']]=oldcfg['control_id']
 assert len(configs)==32 and len({c['control_id'] for c in configs})==32
 code_hashes={n:sha(OLD_CODE/n) for n in old['code_hashes']};assert code_hashes==old['code_hashes']
 extension_hashes={str(p):sha(p) for p in sorted(CODE.glob('*.py'))}
 lock={'configs':{c['control_id']:c for c in configs},'protocol_sha256':sha(OUT/'protocol.json'),'basis_sha256':sha(OUT/'basis.json'),'data_manifest_sha256':sha(OUT/'data/manifest.json'),'tc_hashes':{c['control_id']:old['tc_hashes'][source_ids[c['control_id']]] for c in configs},'vector_hashes':{c['control_id']:old['vector_hashes'][source_ids[c['control_id']]] for c in configs if c['method'] in ['SSV','OPIUM']},'direction_hashes':{c['control_id']:old['direction_hashes'][source_ids[c['control_id']]] for c in configs if c['method']=='CAA'},'code_hashes':code_hashes,'extension_code_hashes':extension_hashes,'created_before_test':True,'source_control_ids':source_ids,'no_test_or_dev_alpha_selection':True,'shared_protocol_sha256':sha(SHARED)}
 dump(OUT/'test_lock.json',lock);dump(OUT/'final_configs.json',configs)
 oldfiles={SOURCE/'test_lock.json',SOURCE/'protocol.json',SOURCE/'basis.json',SOURCE/'support.pt',SOURCE/'data/manifest.json',SOURCE/'assets/complete.json'}
 oldfiles.update((SOURCE/'data').glob('*.jsonl'));oldfiles.update(OLD_CODE.glob('*.py'))
 for s in [42,43,44]:oldfiles.add(SOURCE/'tc'/str(s)/'best_tc.pt')
 oldfiles.update((SOURCE/'controls').glob('*/vector.pt'));oldfiles.update((SOURCE/'directions').glob('*.pt'))
 references=[]
 for cfg in old['configs'].values():
  ident=cfg['control_id'];paths=[SOURCE/'evaluations/test'/ident/n for n in ['target.jsonl','safety.jsonl','complete.json']]+[SOURCE/'scores/test'/(ident+'.jsonl'),SOURCE/'scores/test'/(ident+'.complete.json')]
  oldfiles.update(paths);references.append({**cfg,'source_output':str(SOURCE),'generation_complete':str(paths[2]),'score_complete':str(paths[4])})
 oldfiles.update(Path(p) for p in read(SOURCE/'legacy_library_hashes.json'))
 checked={str(p):sha(p) for p in sorted(oldfiles)}
 for s in [42,43,44]:assert checked[str(SOURCE/'tc'/str(s)/'best_tc.pt')]==old['tc_hashes'][f'S_seed{s}_off']
 for cfg in configs:
  ident=cfg['control_id'];oldid=source_ids[ident]
  if cfg['method'] in ['SSV','OPIUM']:
   tag='T' if cfg['which']=='T' else f"S_seed{cfg['seed']}";p=SOURCE/'controls'/f"{tag}_{cfg['method']}_seed{cfg['seed']}"/'vector.pt';assert checked[str(p)]==old['vector_hashes'][oldid]
  else:
   tag='T' if cfg['which']=='T' else f"S_seed{cfg['seed']}";assert checked[str(SOURCE/'directions'/(tag+'.pt'))]==old['direction_hashes'][oldid]
 for f in read(SOURCE/'assets/complete.json')['files']:assert Path(f['path']).stat().st_size==f['bytes']
 dump(OUT/'source_snapshot.json',{'source_run':str(SOURCE),'files':checked,'links':links,'references':references,'off_reference_alpha':0,'steering_reference_alpha':2,'backbone_manifest_hashes_inherited_from_source_verification':read(SOURCE/'assets/complete.json'),'backbone_files_size_checked':True})
 dump(OUT/'legacy_library_hashes.json',{**read(SOURCE/'legacy_library_hashes.json'),**extension_hashes})
 dump(OUT/'prepare_complete.json',{'model':'qwen3_14b','n_configs':32,'alphas':[3,4],'protocol_sha256':sha(OUT/'protocol.json'),'test_lock_sha256':sha(OUT/'test_lock.json'),'source_snapshot_sha256':sha(OUT/'source_snapshot.json'),'source_code_unchanged':True,'asset_links_verified':True})
 print(json.dumps({'prepared':str(OUT),'configs':32}),flush=True)
if __name__=='__main__':main()
