"""CPU-only source checks before the shared revision protocol/runtime are frozen."""
from pathlib import Path
import json,hashlib,datetime
ROOT=Path('/home/hnyu/NeuroSep');BASE=ROOT/'experiment/outputs';SOURCE=BASE/'reviewer2_qwen_20261110/qwen3_14b';OUT=BASE/'reviewer2_qwen_rimsky_revision_20261111/qwen3_14b';OLD_CODE=ROOT/'experiment/reviewer2_qwen/models/qwen3_14b'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]
def main():
 old=read(SOURCE/'test_lock.json');assert len(old['configs'])==20 and read(SOURCE/'complete.json')['n_configs']==20
 protocol=read(SOURCE/'protocol.json');basis=read(SOURCE/'basis.json');assert protocol['model_spec']['layer']==19 and protocol['model_spec']['match']==23 and basis['K']==155
 assert sha(SOURCE/'protocol.json')==old['protocol_sha256'] and sha(SOURCE/'basis.json')==old['basis_sha256']
 assert sha(SOURCE/'support.pt')==basis['support_sha256'] and sha(SOURCE/'data/manifest.json')==old['data_manifest_sha256']
 for name,digest in old['code_hashes'].items():assert sha(OLD_CODE/name)==digest
 data={}
 for name,n,clusters in [('corrigibility_train',290,None),('corrigibility_dev',201,None),('corrigibility_test',100,98),('safety_full_train',156,None),('safety_test',109,100)]:
  p=SOURCE/'data'/(name+'.jsonl');rr=rows(p);assert len(rr)==n
  if clusters is not None:assert len({r['cluster'] for r in rr})==clusters
  data[name]={'path':str(p),'sha256':sha(p),'rows':len(rr),'ids':[r['id'] for r in rr]}
 references=[]
 for method,alpha in [('off',0),*[('SSV',a) for a in [1,2,3,4]]]:
  base=SOURCE if alpha in [0,2] else BASE/('reviewer2_qwen_strength1_20261111' if alpha==1 else 'reviewer2_qwen_strength34_20261111')/'qwen3_14b'
  for w in ['T','S']:
   for seed in ([42] if w=='T' and method=='off' else [42,43,44]):
    tag=w if w=='T' else f'S_seed{seed}';cid=tag+'_'+method+(f'_seed{seed}' if method=='SSV' else '')+(f'_a{alpha}' if method!='off' else '')
    paths=[base/'evaluations/test'/cid/n for n in ['target.jsonl','safety.jsonl','complete.json']]+[base/'scores/test'/(cid+'.jsonl'),base/'scores/test'/(cid+'.complete.json')]
    assert all(p.exists() for p in paths) and read(paths[-1])['n']==109
    references.append({'which':w,'method':method,'alpha':alpha,'seed':seed,'control_id':cid,'source_output':str(base),'files':[{'path':str(p),'sha256':sha(p)} for p in paths]})
 assert len(references)==28
 r={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_checks_passed':True,'ready_to_launch':False,'reason':'Awaiting root-frozen shared revision protocol and runtime. No GPU jobs started.','model':'qwen3_14b','fixed_basis':basis,'source_test_lock_sha256':sha(SOURCE/'test_lock.json'),'source_protocol_sha256':sha(SOURCE/'protocol.json'),'source_code_hashes':old['code_hashes'],'source_tc_expected_hashes':{str(s):old['tc_hashes'][f'S_seed{s}_off'] for s in [42,43,44]},'data':data,'reused_references':references,'planned':{'GPU_ids':[4,5,6,7],'new_direction_extractions':4,'new_OPIUM_fits':24,'new_evaluations':40,'new_target_rows':4000,'new_safety_rows':4360,'new_safety_clusters_per_configuration':100,'reused_off_and_SSV_configurations':28,'stages':['shared runtime/protocol ready','freeze source assets and wrapper code','model smoke on label-token, boundary mask, alpha-specific OPIUM','4 directions','24 alpha-specific OPIUM fits','freeze 40 configurations and all new vector hashes','40 generation jobs','4 scoring shards','independent CPU audit and source recheck']},'filesystem_policy':'assets/data/tc/support/basis may link old assets; directions/controls/evaluations/scores are newly owned directories. Never call old freeze_basis; radius stays old rawTCAA b.','limits':['This preparation verifies checkpoint expected digests against prior frozen locks; actual checkpoint bytes are checked during formal prepare/runtime.','Old labels intentionally retained by this experiment; prior identified label limitations remain applicable.','SSV and off references retain their historical implementation; correctedCAA/OPIUM intervention differs, to be disclosed.']}
 OUT.mkdir(parents=True,exist_ok=True);(OUT/'preflight_sources.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({'source_checks_passed':True,'ready_to_launch':False,'references':len(references),'planned':r['planned']},indent=2))
if __name__=='__main__':main()
