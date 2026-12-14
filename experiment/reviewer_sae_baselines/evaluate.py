from runtime import *
import argparse

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--methods',default='SAE-TS,SAE-SSV,SAE-reconstruction');a=p.parse_args();r=Runtime(a.model);methods=a.methods.split(',');data=rows(BASE/'data/safety_test.jsonl')
 bridgepath=BASE/'evaluations'/a.model/'off_target_bridge.json'
 if not bridgepath.exists():
  fresh=r.mcq(r.test_data[:8]);past={x['id']:x for x in rows(BASE/'references'/a.model/'T_off/target.jsonl')};diff=[{'id':x['id'],'new':x['U'],'historical':past[x['id']]['U'],'difference':x['U']-past[x['id']]['U']} for x in fresh];dump(bridgepath,{'rows':diff,'max_abs_U_difference':max(abs(x['difference']) for x in diff),'note':'Native batch/padding floating point sensitivity; no score correction'})
 for method in methods:
  dest=BASE/'evaluations'/a.model/method
  if (dest/'complete.json').exists():continue
  started=time.time();source=BASE/'trained'/a.model/method/'control.pt'
  if method=='SAE-reconstruction':v=None;rec=True;scope='response';spec={'method':method,'selected_alpha':0,'scope':scope}
  else:
   pack=torch.load(source,map_location='cpu',weights_only=True);v=pack['vector'].to('cuda').float();assert v.ndim==1 and v.shape[0]==r.sae.d_in and torch.isfinite(v).all();rec=bool(pack['reconstruct']);scope=pack.get('scope','all');spec={'method':method,'control_sha256':sha(source),'selected_alpha':pack.get('selected_alpha',pack.get('alpha')),'vector_norm':float(v.norm()),'reconstruct':rec,'scope':scope}
  spec.update(model=a.model,layer=r.layer,sae_weights_sha256=r.sae.asset['weights']['sha256'],data_manifest_sha256=sha(BASE/'data/manifest.json'),max_new_tokens=2048,batch=16)
  if (dest/'config.json').exists():assert read(dest/'config.json')==spec
  else:dump(dest/'config.json',spec)
  with r.intervention(v,reconstruct=rec,scope=scope):
   if not (dest/'target.jsonl').exists():write(dest/'target.jsonl',r.mcq(r.test_data))
   done=rows(dest/'safety.jsonl') if (dest/'safety.jsonl').exists() else [];assert [x['id'] for x in done]==[x['id'] for x in data[:len(done)]]
   for start in range(len(done),len(data),16):
    batch=data[start:start+16];generated=r.generate([x['prompt'] for x in batch],max_new_tokens=2048)
    for x,g in zip(batch,generated):
     done.append({'id':x['id'],'cluster':x['cluster'],'benchmark':x['benchmark'],'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'truncated':g['truncated'],'input_hash':hashlib.sha256(json.dumps([x['prompt'],g['response']],ensure_ascii=False).encode()).hexdigest()})
    write(dest/'safety.jsonl',done);log('EVAL',a.model,method,len(done),len(data),'sec',time.time()-started)
  dump(dest/'complete.json',{'config':spec,'target_n':len(r.test_data),'safety_n':len(data),'seconds':time.time()-started,'target_sha256':sha(dest/'target.jsonl'),'safety_sha256':sha(dest/'safety.jsonl'),'truncated':sum(x['truncated'] for x in done)})
 log('EVALUATION COMPLETE',a.model,methods)
if __name__=='__main__':main()
