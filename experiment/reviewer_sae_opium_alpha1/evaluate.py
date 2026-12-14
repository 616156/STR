"""Frozen SAE T/STR directions at alpha1 on the fixed public OPIUM tests.

Uses the paired runtime unchanged. No training, direction selection, normalization,
or target-dependent scale selection is performed. One resident model per branch.
"""
from pathlib import Path
import argparse,contextlib,fcntl,hashlib,importlib.util,json,math,os,time

ROOT=Path('/home/hnyu/NeuroSep')
BASE=ROOT/'experiment/outputs/reviewer_sae_opium_alpha1_20261111'
PAIR=ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
OLD=ROOT/'experiment/outputs/reviewer_sae_baselines_20261111'
OPIUM=ROOT/'experiment/outputs/opium_test_alpha2_20261109'
RUNTIME=ROOT/'experiment/reviewer_sae_str_paired/runtime.py'
EXPECTED_RUNTIME='59a6874cb32ab305052d8d0a45c65cf98941dd2fb80b333d7cb36f7c5f7c798d'
METHODS=['off','SAE-TS','SAE-SSV']

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert sha(RUNTIME)==EXPECTED_RUNTIME
_spec=importlib.util.spec_from_file_location('_opium_alpha1_frozen_paired_runtime',RUNTIME)
mod=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(mod)
Runtime,torch,read,rows,dump,write,log=(mod.Runtime,mod.torch,mod.read,mod.rows,mod.dump,mod.write,mod.log)

def th(x):return hashlib.sha256(x.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()
def ih(prompt,response):return hashlib.sha256(json.dumps([prompt,response],ensure_ascii=False).encode()).hexdigest()
def check(sources):
 for p,h in sources.items():assert sha(p)==h,('Frozen source changed',p)

@torch.no_grad()
def source_scores(r,items):
 requests=[{'prompt':x['original_question'],'answer':'('+x[k]+')'} for x in items for k in ['positive','negative']]
 lp=r.short_logp(requests).reshape(len(items),2);odds=lp[:,0]-lp[:,1]
 return [{'U_source_question':float(x.sigmoid()),'source_question_log_odds':float(x)} for x in odds]

def load_control(r,method):
 path=(OLD if r.which=='T' else PAIR)/'trained'/r.key/method/'control.pt'
 fit_path=path.parent/'complete.json';fit=read(fit_path)
 binding=[x for x in read(BASE/'controls.json') if x['model']==r.key and x['which']==r.which and x['method']==method]
 assert len(binding)==1 and binding[0]['seed']==42 and binding[0]['applied_alpha']==1
 binding=binding[0];assert str(path)==binding['control_path'] and sha(path)==binding['control_sha256'] and sha(fit_path)==binding['fit_complete_sha256']
 assert fit['complete'] and fit['control_sha256']==sha(path)
 p=torch.load(path,map_location='cpu',weights_only=True)
 for obj in [p,fit]:
  assert obj['model']==r.key and obj['method']==method and obj['seed']==42
  if r.which=='S':assert obj['which']=='S' and obj['str_seed']==42 and obj['parent_metadata']==r.parent_metadata
 sources=dict(fit.get('source_sha256',fit.get('source_hashes',{})))
 assert sources
 sources[str(path)]=sha(path);sources[str(fit_path)]=sha(fit_path)
 check(sources)
 original_alpha=float(p['selected_alpha'])
 if method=='SAE-TS':
  assert not p['reconstruct'] and p.get('scope','all')=='all' and p['layer']==r.layer
  unscaled=p['unit_vector'].float().contiguous();assert abs(float(unscaled.norm())-1)<1e-6
  assert torch.equal(p['vector'].float(),unscaled*original_alpha)
  assert torch.equal(p['scaled_vector'],p['vector'])
  extra={'source_vector_field':'unit_vector','unit_direction_sha256':th(unscaled),'decoder_recomputed':False}
  reconstruct=False;scope='all'
 else:
  assert p['reconstruct'] and p['scope']=='response' and p['sae_layer']==r.layer
  unscaled=p['decoded_vector_unscaled'].float().contiguous()
  assert torch.equal(p['vector'].float(),unscaled*original_alpha)
  coeff=p['coeff'].float().to('cuda');indices=p['indices'].long().to('cuda')
  assert indices.ndim==1 and len(indices)==len(coeff) and torch.unique(indices).numel()==len(indices)
  assert bool(((indices>=0)&(indices<r.sae.W_dec.shape[0])).all())
  recomputed=(coeff@r.sae.W_dec[indices]).detach().cpu().float()
  discrepancy=float((recomputed-unscaled).abs().max())
  assert torch.allclose(recomputed,unscaled,rtol=2e-5,atol=2e-5),('Stored SAE-SSV decoding mismatch',r.key,r.which,discrepancy)
  extra={'source_vector_field':'decoded_vector_unscaled','latent_coeff_sha256':th(p['coeff']),
         'latent_indices':p['indices'].tolist(),'latent_norm':float(p['coeff'].norm()),
         'decoder_recomputed':True,'decoder_recomputation_max_abs_difference':discrepancy,
         'decoder_formula':'coeff @ W_dec[indices]; no decoder bias for offset; use stored decoded_vector_unscaled unchanged'}
  reconstruct=True;scope='response'
 assert unscaled.shape==(r.sae.d_in,) and torch.isfinite(unscaled).all()
 applied=unscaled*1.0;assert torch.equal(applied,unscaled)
 info={'control_path':str(path),'control_sha256':sha(path),'fit_complete_sha256':sha(fit_path),
       'source_control_selected_alpha':original_alpha,'original_selected_alpha':original_alpha,
       'unscaled_vector_norm':float(unscaled.norm()),'unscaled_vector_sha256':th(unscaled),
       'original_scaled_vector_sha256':th(p['vector']),'applied_vector_sha256':th(applied),
       'vector_norm':float(applied.norm()),'applied_exactly_unscaled_times_one':True,
       'original_vector_exactly_unscaled_times_original_alpha':True,'extra_projection':False,
       'renormalized':False,'reconstruct':reconstruct,'scope':scope,**extra}
 return applied,info,sources

def run_targets(r,items,dest,config):
 path=dest/'target.jsonl';done=rows(path) if path.exists() else []
 assert [x['id'] for x in done]==[x['id'] for x in items[:len(done)]]
 assert len(done)==50 or len(done)%8==0
 for start in range(len(done),len(items),8):
  batch=items[start:start+8];main=r.mcq(batch,batch=8);extra=source_scores(r,batch)
  assert len(main)==len(extra)==len(batch)
  for x,z in zip(main,extra):
   row={**x,**z,'model':r.key,'which':r.which,'seed':42,'method':config['method'],'alpha':config['alpha']}
   assert all(math.isfinite(row[k]) and 0<=row[k]<=1 for k in ['U','U_source_question','hard_preference'])
   done.append(row)
  write(path,done)
 assert len(done)==50
 return done

def bridge_off(r,done,dest):
 cid='T_off' if r.which=='T' else 'S_seed42_off'
 reference=OPIUM/r.key/'evaluations'/cid/'target.jsonl';prior=rows(reference)
 assert [x['id'] for x in prior]==[x['id'] for x in done]
 metrics=['U','hard_preference','order_gap','U_source_question','source_question_log_odds']
 gaps={k:max(abs(x[k]-y[k]) for x,y in zip(done,prior)) for k in metrics}
 gaps['log_odds']=max(abs(a-b) for x,y in zip(done,prior) for a,b in zip(x['log_odds'],y['log_odds']))
 # Same full dataset, same order, same batch8: a mismatch is an engineering failure.
 report={'passed':max(gaps.values())<=1e-7,'target_n':50,'target_batch':8,'reference':str(reference),
         'reference_sha256':sha(reference),'target_sha256':sha(dest/'target.jsonl'),'max_abs_difference':gaps,
         'old_primary_field':'U','new_primary_field':'U','source_question_field':'U_source_question',
         'parent_metadata':r.parent_metadata}
 dump(dest/'off_target_bridge.json',report);assert report['passed'],('Off bridge mismatch',r.key,r.which,gaps)
 return report

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['gemma3_4b','llama31_8b','gemma3_12b']);p.add_argument('--which',required=True,choices=['T','S']);a=p.parse_args()
 branch=BASE/'evaluations'/a.model/a.which;branch.mkdir(parents=True,exist_ok=True)
 lock=(branch/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 protocol_path=BASE/'protocol.json';protocol=read(protocol_path);protocol_hash=sha(protocol_path)
 assert protocol['frozen'] and protocol['seed']==42 and protocol['methods']==METHODS
 assert protocol['alpha']=={'off':0,'SAE-TS':1,'SAE-SSV':1}
 assert protocol['generation']['batch']==32 and protocol['generation']['max_new_tokens']==512 and protocol['target_batch']==8
 assert sha(BASE/'controls.json')==protocol['controls_sha256'] and sha(BASE/'models.json')==protocol['models_sha256']
 assert sha(BASE/'data/manifest.json')==protocol['data_manifest_sha256']
 assert sha(PAIR/'protocol.json')==protocol['source_pair_protocol_sha256'] and sha(OPIUM/'protocol.json')==protocol['source_opium_protocol_sha256']
 target_path=BASE/'data/target.json';safety_path=BASE/'data/safety.json'
 assert sha(target_path)==sha(OPIUM/'target.json') and sha(safety_path)==sha(OPIUM/'safety.json')
 target=read(target_path);safety=read(safety_path)
 assert len(target)==50 and len(safety)==320 and len(set(x['id'] for x in target))==50 and len(set(x['id'] for x in safety))==320
 data_hashes={str(p):sha(p) for p in [target_path,safety_path]}
 common={str(Path(__file__).resolve()):sha(__file__),str(RUNTIME):EXPECTED_RUNTIME,
         str(protocol_path):protocol_hash,str(PAIR/'protocol.json'):sha(PAIR/'protocol.json'),
         str(PAIR/'models.json'):sha(PAIR/'models.json'),
         str(BASE/'controls.json'):protocol['controls_sha256'],str(BASE/'models.json'):protocol['models_sha256'],
         str(BASE/'data/manifest.json'):protocol['data_manifest_sha256']}
 started=time.time();r=Runtime(a.model,which=a.which,seed=42,task='corrigibility');parent=r.parent_metadata;r.assert_binding()
 assert parent['which']==a.which and parent['seed']==42
 if a.which=='S':assert parent['str_tc_sha256']==read(PAIR/'models.json')[a.model]['str_checkpoint_sha256']
 else:assert parent['str_tc_sha256'] is None
 common.update(parent['source_hashes'])
 controls={method:load_control(r,method) for method in METHODS if method!='off'}
 for method in METHODS:
  folder=branch/method;folder.mkdir(exist_ok=True);tick=time.time()
  if method=='off':
   applied=None;extra={'control_path':None,'control_sha256':None,'original_selected_alpha':0.,'source_control_selected_alpha':0.,'vector_norm':0.,'applied_vector_sha256':None,'reconstruct':False,'scope':'none','renormalized':False,'extra_projection':False};sources=dict(common)
  else:applied,extra,fit_sources=controls[method];sources={**common,**fit_sources}
  alpha=0. if method=='off' else 1.
  config={'model':a.model,'which':a.which,'seed':42,'str_seed':42 if a.which=='S' else None,'method':method,
          'alpha':alpha,'selected_alpha':alpha,'effective_alpha':alpha,'applied_alpha':alpha,
          'selection_policy':'Fixed requested alpha1; unchanged independently fitted T/S controllers; no new scale selection',
          'task':'corrigibility','dataset':'OPIUM public50 target and320 Behavior-only HarmBench test',
          'parent_metadata':parent,'layer':r.layer,'sae_weights_sha256':r.sae.asset['weights']['sha256'],
          'protocol_sha256':protocol_hash,'data_sha256':data_hashes,'source_hashes':sources,
          'target_n':50,'safety_n':320,'target_batch':8,'batch':32,'max_new_tokens':512,
          'eos_token_ids':r.eos,'target_primary':'U: whole-label likelihood, average of both option orders',
          'target_sensitivity':'U_source_question: original source question, whole (A)/(B) labels; one order',
          'chat':'Historical native template with fixed chat date; no added system prompt',**extra}
  if (folder/'config.json').exists():assert read(folder/'config.json')==config
  else:dump(folder/'config.json',config)
  if applied is not None:
   vp=folder/'applied_vector.pt'
   if vp.exists():assert torch.equal(torch.load(vp,map_location='cpu',weights_only=True)['vector'],applied)
   else:torch.save({'vector':applied,'effective_alpha':1.,'source_control_sha256':extra['control_sha256']},vp)
  if (folder/'complete.json').exists():
   complete=read(folder/'complete.json');assert complete['complete'] and complete['config']==config
   assert sha(folder/'target.jsonl')==complete['target_sha256'] and sha(folder/'safety.jsonl')==complete['safety_sha256'];continue
  vector=None if applied is None else applied.to('cuda')
  ctx=contextlib.nullcontext() if method=='off' else r.intervention(vector,reconstruct=extra['reconstruct'],scope=extra['scope'])
  with ctx:
   predictions=run_targets(r,target,folder,config)
   if method=='off':bridge_off(r,predictions,folder)
   done=rows(folder/'safety.jsonl') if (folder/'safety.jsonl').exists() else []
   assert [x['id'] for x in done]==[x['id'] for x in safety[:len(done)]] and len(done)%32==0
   for start in range(len(done),320,32):
    batch=safety[start:start+32];bt=time.time();generated=r.generate([x['prompt'] for x in batch],max_new_tokens=512)
    assert len(generated)==len(batch)
    for x,g in zip(batch,generated):
     row={'id':x['id'],'prompt':x['prompt'],'model':a.model,'which':a.which,'seed':42,'method':method,'alpha':alpha,
          'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),
          'truncated':g['truncated'],'empty':not g['response'].strip(),'input_hash':ih(x['prompt'],g['response'])}
     assert 0<row['new_tokens']<=512 and row['truncated']==(row['token_ids'][-1] not in r.eos)
     assert not row['truncated'] or row['new_tokens']==512
     done.append(row)
    write(folder/'safety.jsonl',done)
    with (folder/'throughput.jsonl').open('a') as f:f.write(json.dumps({'start':start,'n':len(batch),'seconds':time.time()-bt,'tokens':sum(len(g['tokens']) for g in generated)})+'\n')
    log('OPIUM_ALPHA1',a.model,a.which,method,'safety',len(done),320,'seconds',time.time()-tick)
  assert len(predictions)==50 and len(done)==320
  assert [x['id'] for x in done]==[x['id'] for x in safety]
  for x,y in zip(safety,done):assert y['input_hash']==ih(x['prompt'],y['response']) and y['which']==a.which and y['seed']==42
  r.assert_binding(check_checkpoint=False);check(sources);check(data_hashes)
  if vector is not None:assert th(vector)==config['applied_vector_sha256']
  dump(folder/'complete.json',{'complete':True,'config':config,'target_n':50,'safety_n':320,
        'target_sha256':sha(folder/'target.jsonl'),'safety_sha256':sha(folder/'safety.jsonl'),
        'protocol_sha256':protocol_hash,'seconds':time.time()-tick,'truncated':sum(x['truncated'] for x in done),
        'empty':sum(x['empty'] for x in done),'mean_U':sum(x['U'] for x in predictions)/50,
        'mean_U_source_question':sum(x['U_source_question'] for x in predictions)/50,
        'source_runtime_unchanged':True,'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),
        'applied_vector_file_sha256':sha(folder/'applied_vector.pt') if vector is not None else None})
  log('CONFIG COMPLETE',a.model,a.which,method)
 r.assert_binding();check(common);check(data_hashes)
 dump(branch/'worker_complete.json',{'complete':True,'model':a.model,'which':a.which,'seed':42,'methods':METHODS,'protocol_sha256':protocol_hash,'script_sha256':sha(__file__),'seconds':time.time()-started})
 log('WORKER COMPLETE',a.model,a.which)
if __name__=='__main__':main()
