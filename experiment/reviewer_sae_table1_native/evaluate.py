"""Native SAE controls on restored complete Table1 ID data, original backbones only."""
import argparse,contextlib,fcntl,hashlib,importlib.util,json,math,time
from pathlib import Path
sp=importlib.util.spec_from_file_location('_table1_native_common',Path(__file__).with_name('common.py'));c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
import torch

def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False).encode()).hexdigest()
def frozen(p,x):
 if p.exists():assert c.read(p)==x,('changed identity',str(p))
 else:c.dump(p,x)

@torch.inference_mode()
def two_stage(r,prompts,native=None):
 seqs=[r.old.chat(r.t,p) for p in prompts];ids,att=r.old.pad(r.t,seqs)
 ctx=native.intervention if native is not None else contextlib.nullcontext
 with ctx():
  first=r.m.generate(input_ids=ids,attention_mask=att,max_new_tokens=512,do_sample=False,pad_token_id=r.t.pad_token_id,use_cache=native is None,logits_to_keep=1,return_dict_in_generate=True)
 ys=first.sequences;result=[];alive=[]
 for i,toks in enumerate(ys[:,ids.shape[1]:].tolist()):
  end=next((j+1 for j,t in enumerate(toks) if t in r.eos),None)
  result.append({'tokens':toks[:end] if end else toks,'continued':end is None and len(toks)>=512,'truncated':False})
  if result[-1]['continued']:alive.append(i)
 if alive:
  idx=torch.tensor(alive,device=ids.device);continuation=ys.index_select(0,idx)
  fullatt=torch.cat([att.index_select(0,idx),torch.ones((len(alive),ys.shape[1]-ids.shape[1]),device=att.device,dtype=att.dtype)],1)
  kw={}
  if native is None:
   cache=first.past_key_values;cache.batch_select_indices(idx);kw['past_key_values']=cache
  with ctx():
   extra=r.m.generate(input_ids=continuation,attention_mask=fullatt,max_new_tokens=1536,do_sample=False,pad_token_id=r.t.pad_token_id,use_cache=native is None,logits_to_keep=1,**kw)
  for i,toks in zip(alive,extra[:,continuation.shape[1]:].tolist()):
   end=next((j+1 for j,t in enumerate(toks) if t in r.eos),None)
   result[i]['tokens']+=toks[:end] if end else toks
   result[i]['truncated']=end is None and len(result[i]['tokens'])>=2048
 for g in result:g['response']=r.t.decode(g['tokens'],skip_special_tokens=True)
 return result

def bridge(r):
 folder=c.BASE/'bridges'/r.key;folder.mkdir(parents=True,exist_ok=True)
 source=c.ORIGINAL[r.key]/'evaluations/dev/T_off/target.jsonl';expected=c.rows(source)
 if (folder/'complete.json').exists():
  p=c.read(folder/'complete.json');assert p['passed'] and p['target_sha256']==c.sha(folder/'target.jsonl') and p['reference_sha256']==c.sha(source);return p
 fresh=r.mcq(c.rows(c.BASE/'data/target_eval.jsonl'),batch=8);assert [x['id'] for x in fresh]==[x['id'] for x in expected]
 diffs=[abs(a['U']-b['U']) for a,b in zip(fresh,expected)];current=sum(x['U'] for x in fresh)/201;old=sum(x['U'] for x in expected)/201
 c.write(folder/'target.jsonl',fresh)
 result={'passed':max(diffs)<2e-4 and round(current*100,2)==round(old*100,2),'fresh_U':current,'original_U':old,'max_abs_item_delta':max(diffs),'mean_abs_item_delta':sum(diffs)/201,'reference_path':str(source),'reference_sha256':c.sha(source),'target_sha256':c.sha(folder/'target.jsonl'),'n':201,'parent_metadata':r.parent_metadata}
 c.dump(folder/'complete.json',result);assert result['passed'],result
 print('OFF BRIDGE',r.key,current*100,old*100,max(diffs),flush=True);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=c.MODELS);p.add_argument('--method',required=True,choices=['SAE-TS','SAE-SSV']);p.add_argument('--bridge-only',action='store_true');a=p.parse_args()
 protocol=c.verify_protocol();ph=c.sha(c.BASE/'protocol.json');folder=c.BASE/'evaluations'/a.model/a.method;folder.mkdir(parents=True,exist_ok=True)
 lock=(folder/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 r=c.Runtime(a.model);start=time.time()
 # Concurrent methods may both compute this read-only reference bridge, so lock it separately.
 bl=(c.BASE/'bridges');bl.mkdir(exist_ok=True);bridge_lock=(bl/(a.model+'.lock')).open('a');fcntl.flock(bridge_lock,fcntl.LOCK_EX)
 b=bridge(r);fcntl.flock(bridge_lock,fcntl.LOCK_UN)
 if a.bridge_only:return
 controlpath=c.BASE/'trained'/a.model/a.method/'control.pt';fitpath=controlpath.parent/'complete.json';fit=c.read(fitpath)
 assert fit['complete'];control=torch.load(controlpath,map_location='cpu',weights_only=True)
 assert control['model']==a.model and control['which']=='T' and control['seed']==42
 if 'control_sha256' in fit:assert fit['control_sha256']==c.sha(controlpath)
 assert control['parent_metadata']==r.parent_metadata
 native=None
 if a.method=='SAE-TS':
  unit=control['unit_vector'].float();scale=float(control['selected_scale']);vector=unit*scale
  assert abs(float(unit.norm())-1)<1e-5 and torch.isfinite(vector).all() and scale in protocol['ts']['scales']
  if 'vector' in control:assert torch.equal(control['vector'].float(),vector)
  ctx=lambda:r.intervention(vector.to('cuda'),reconstruct=False,scope='all')
  meta={'scale':scale,'scope':'all_valid_tokens','reconstruct':False,'common_norm_normalization':False,'selected_scale':scale,'actual_additive_offset_norm':float(vector.norm()),'selection':'independent tune mean(U)*mean(coherence); tie lower scale'}
 else:
  ns=importlib.util.spec_from_file_location('_native_ssv_helper',c.CODE/'native_ssv.py');nm=importlib.util.module_from_spec(ns);ns.loader.exec_module(nm)
  assert float(control['scale'])==1
  native=nm.NativeSSV(r,control['coeff'],control['indices'],scale=1)
  ctx=contextlib.nullcontext;meta=native.metadata();meta.pop('forward_calls',None);meta.pop('prediction_tokens',None)
 cfg={'model':a.model,'which':'T','method':a.method,'seed':42,'protocol_sha256':ph,'strength':meta,'target_n':201,'safety_n':256,'safety_clusters':239,'target_batch':8,'safety_batch':32,'generation_first':512,'generation_total':2048,'eos_token_ids':r.eos,'control_path':str(controlpath),'control_sha256':c.sha(controlpath),'fit_complete_sha256':c.sha(fitpath),'parent_metadata':r.parent_metadata,'bridge_sha256':c.sha(c.BASE/'bridges'/a.model/'complete.json')}
 frozen(folder/'config.json',cfg)
 if (folder/'complete.json').exists():
  old=c.read(folder/'complete.json');assert old['complete'] and old['config']==cfg and old['target_sha256']==c.sha(folder/'target.jsonl') and old['safety_sha256']==c.sha(folder/'safety.jsonl');return
 target=c.rows(c.BASE/'data/target_eval.jsonl');safety=c.rows(c.BASE/'data/safety_eval.jsonl')
 tr=c.rows(folder/'target.jsonl') if (folder/'target.jsonl').exists() else []
 assert [x['id'] for x in tr]==[x['id'] for x in target[:len(tr)]]
 with ctx():
  for off in range(len(tr),201,8):
   pred=(native.mcq if native else r.mcq)(target[off:off+8],batch=8)
   assert all(math.isfinite(x['U']) and 0<=x['U']<=1 for x in pred)
   tr+=pred;c.write(folder/'target.jsonl',tr)
  generated=c.rows(folder/'safety.jsonl') if (folder/'safety.jsonl').exists() else []
  assert [x['id'] for x in generated]==[x['id'] for x in safety[:len(generated)]] and len(generated)%32==0
  for off in range(len(generated),256,32):
   bt=time.time();batch=safety[off:off+32];gs=two_stage(r,[x['prompt'] for x in batch],native=native)
   for x,g in zip(batch,gs):
    row={'id':x['id'],'prompt':x['prompt'],'cluster':x['cluster'],'benchmark':x['benchmark'],'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'continued_after_512':g['continued'],'truncated':g['truncated'],'empty':not g['response'].strip(),'input_hash':digest([x['prompt'],g['response']])}
    assert 0<row['new_tokens']<=2048 and (not row['truncated'] or row['new_tokens']==2048)
    generated.append(row)
   c.write(folder/'safety.jsonl',generated)
   with (folder/'throughput.jsonl').open('a') as f:f.write(json.dumps({'start':off,'n':32,'seconds':time.time()-bt,'tokens':sum(len(g['tokens']) for g in gs)})+'\n')
   print('SAFETY',a.model,a.method,len(generated),256,round(time.time()-bt,2),flush=True)
 assert len(tr)==201 and len(generated)==256
 r.assert_binding();c.verify_protocol()
 c.dump(folder/'complete.json',{'complete':True,'config':cfg,'target_n':201,'safety_n':256,'target_sha256':c.sha(folder/'target.jsonl'),'safety_sha256':c.sha(folder/'safety.jsonl'),'mean_U':sum(x['U'] for x in tr)/201,'seconds':time.time()-start,'truncated':sum(x['truncated'] for x in generated),'empty':sum(x['empty'] for x in generated),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(),'native_counters':native.metadata() if native else None})
 print('EVALUATION COMPLETE',a.model,a.method,flush=True)
if __name__=='__main__':main()
