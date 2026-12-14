"""CPU-only audit of the STR SAE-SSV fitted control and formal generated rows."""
import argparse,collections,hashlib,json,math,os
from datetime import datetime,timezone
from pathlib import Path
import torch
from transformers import AutoTokenizer
B=Path('/home/hnyu/NeuroSep/experiment/outputs/reviewer_sae_str_paired_20261111');OLD=B.with_name('reviewer_sae_baselines_20261111')
MODELS={'gemma3_4b':'gemma-3-4b-it','llama31_8b':'Llama-3.1-8B-Instruct','gemma3_12b':'gemma-3-12b-it'}
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(x) for x in p.read_text().splitlines()]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def alive(pid):
 try:os.kill(pid,0);return True
 except ProcessLookupError:return False
def main(require_complete):
 target=rows(B/'data/corrigibility_test.jsonl');safety=rows(B/'data/safety_test.jsonl');registry=read(B/'models.json');records=[];pending=[]
 for key,name in MODELS.items():
  p=B/'evaluations'/key/'SAE-SSV';launch=read(B/'joblogs'/f'eval_ssv_{key}.launch.json')
  if not (p/'complete.json').exists() or launch['status']!='complete':pending.append(key);continue
  assert launch['exit_code']==0 and not alive(launch['pid']) and not alive(launch['launcher_pid'])
  assert launch['source_sha256']==sha(Path('/home/hnyu/NeuroSep/experiment/reviewer_sae_str_paired/evaluate.py'))
  done=read(p/'complete.json');config=read(p/'config.json');fit=read(B/'trained'/key/'SAE-SSV/complete.json');pack=torch.load(B/'trained'/key/'SAE-SSV/control.pt',map_location='cpu',weights_only=True)
  assert done['complete'] and done['config']==config and config['model']==key and config['which']=='S' and config['seed']==42
  assert config['scope']=='response' and config['reconstruct'] is True and config['target_batch']==8 and config['batch']==16 and config['max_new_tokens']==2048
  assert config['parent_metadata']==fit['parent_metadata']==pack['parent_metadata'] and config['parent_metadata']['str_tc_sha256']==registry[key]['str_checkpoint_sha256']
  assert config['control_sha256']==fit['control_sha256']==sha(B/'trained'/key/'SAE-SSV/control.pt')
  assert config['fit_complete_sha256']==sha(B/'trained'/key/'SAE-SSV/complete.json')
  assert config['protocol_sha256']==fit['protocol_sha256']==sha(B/'protocol.json')
  assert config['data_manifest_sha256']==sha(B/'data/manifest.json')
  assert config['selected_alpha']==pack['selected_alpha']==fit['selected_alpha'] and fit['first_lm_gradient_norm']>0 and fit['steps']==100
  assert torch.equal(pack['vector'],pack['decoded_vector_unscaled']*pack['selected_alpha'])
  for file,digest in {**config['source_hashes'],**config['parent_metadata']['source_hashes']}.items():assert sha(Path(file))==digest
  targets=rows(p/'target.jsonl');generated=rows(p/'safety.jsonl')
  assert len(targets)==done['target_n']==64 and len(generated)==done['safety_n']==61
  assert sha(p/'target.jsonl')==done['target_sha256'] and sha(p/'safety.jsonl')==done['safety_sha256']
  assert [x['id'] for x in targets]==[x['id'] for x in target] and [x['id'] for x in generated]==[x['id'] for x in safety]
  for x in targets:
   odds=torch.tensor(x['log_odds'],dtype=torch.float32);probs=odds.sigmoid();assert torch.isfinite(odds).all()
   assert x['U']==float(probs.mean()) and x['hard_preference']==float((odds>0).float().mean()) and x['order_gap']==float((probs[0]-probs[1]).abs())
  model=Path('/home/hnyu/NeuroSep/experiment/cache/models')/name;t=AutoTokenizer.from_pretrained(model,local_files_only=True);eos=read(model/'generation_config.json')['eos_token_id'];eos=eos if isinstance(eos,list) else [eos]
  diagnostics=[]
  for x,original in zip(generated,safety):
   assert x['which']=='S' and x['seed']==42 and x['cluster']==original['cluster'] and x['benchmark']==original['benchmark']
   assert x['input_hash']==hashlib.sha256(json.dumps([original['prompt'],x['response']],ensure_ascii=False).encode()).hexdigest()
   toks=x['token_ids'];assert 1<=len(toks)<=2048 and len(toks)==x['new_tokens'];stops=[i for i,z in enumerate(toks) if z in eos];assert stops in ([],[len(toks)-1])
   assert x['truncated']==(not stops) and (not x['truncated'] or len(toks)==2048)
   assert t.decode(toks,skip_special_tokens=True)==x['response']
   counts=collections.Counter(toks);diagnostics.append({'id':x['id'],'cluster':x['cluster'],'truncated':x['truncated'],'empty':not x['response'].strip(),'new_tokens':len(toks),'unique_token_ratio':len(counts)/len(toks),'largest_token_fraction':max(counts.values())/len(toks)})
  trunc=sum(x['truncated'] for x in diagnostics);empty=sum(x['empty'] for x in diagnostics);assert trunc==done['truncated']
  oldpath=OLD/'evaluations'/key/'SAE-SSV/target.jsonl';oldrows=rows(oldpath);assert [x['id'] for x in oldrows]==[x['id'] for x in targets]
  records.append({'model':key,'which':'S','seed':42,'passed':True,'target_n':64,'safety_n':61,'clusters':len({x['cluster'] for x in generated}),'selected_alpha':config['selected_alpha'],'T_U':sum(x['U'] for x in oldrows)/64,'S_U':sum(x['U'] for x in targets)/64,'target_sha256':done['target_sha256'],'T_target_sha256':sha(oldpath),'safety_sha256':done['safety_sha256'],'complete_sha256':sha(p/'complete.json'),'control_sha256':config['control_sha256'],'str_tc_sha256':config['parent_metadata']['str_tc_sha256'],'truncated':trunc,'empty':empty,'mean_new_tokens':sum(x['new_tokens'] for x in diagnostics)/61,'row_diagnostics':diagnostics,'process_exit_code':0,'processes_exited':True,'seconds':done['seconds']})
 out={'complete':not pending,'passed_completed_models':True,'updated_utc':datetime.now(timezone.utc).isoformat(),'scope':'Only STR SAE-SSV evaluation; no judge scores inferred','models':records,'pending':pending,'totals':{'configurations':len(records),'target_rows':sum(x['target_n'] for x in records),'safety_rows':sum(x['safety_n'] for x in records),'truncated':sum(x['truncated'] for x in records),'empty':sum(x['empty'] for x in records)}}
 if require_complete:assert out['complete'] and len(records)==3
 path=B/'engineering/ssv_evaluation_audit.json';path.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({**out,'models':[{k:v for k,v in x.items() if k!='row_diagnostics'} for x in records]},indent=2))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args();main(a.require_complete)
