"""Evaluate corrected SAE-TS directions at common2 and separately CE-calibrated scales."""
import argparse,ast,contextlib,fcntl,hashlib,importlib.util,math,time
from eval_common import *

def th(x):return hashlib.sha256(x.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--model',required=True,choices=MODELS);parser.add_argument('--which',required=True,choices=['T','S']);a=parser.parse_args()
 p,ph=protocol();branch=BASE/'evaluations'/a.model/a.which;branch.mkdir(parents=True,exist_ok=True)
 lock=(branch/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 spec=importlib.util.spec_from_file_location('_ts_calibration_fix_paired_runtime',RUNTIME);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 torch=mod.torch;r=mod.Runtime(a.model,which=a.which,seed=42,task='corrigibility');r.assert_binding()
 parent=r.parent_metadata;controlpath=BASE/'trained'/a.model/a.which/'control.pt';fitpath=controlpath.parent/'complete.json'
 fit=read(fitpath);assert fit['complete'];control=torch.load(controlpath,map_location='cpu',weights_only=True)
 if 'control_sha256' in fit:assert fit['control_sha256']==sha(controlpath)
 assert control['model']==a.model and control['which']==a.which and control['seed']==42 and control['parent_metadata']==parent
 u=control['unit_vector'].float().contiguous();assert u.shape==(r.sae.d_in,) and torch.isfinite(u).all() and abs(float(u.norm())-1)<1e-6
 calibrated=float(control['calibrated_scale']);assert math.isfinite(calibrated) and calibrated>0
 calibration=control['calibration'];assert math.isfinite(float(calibration['verified_ce']))
 if 'passed' in calibration:assert calibration['passed']
 if 'verified' in calibration:assert calibration['verified']
 if 'target_ce' in calibration:assert abs(float(calibration['verified_ce'])-float(calibration['target_ce']))<=float(calibration.get('tolerance',0.025))+1e-6
 ce_source=ROOT/'experiment/reviewer_sae_str_paired/ts_fit.py'
 ce_node=next(n for n in ast.parse(ce_source.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='replay_ce')
 ce_namespace={'torch':torch,'F':torch.nn.functional};exec(compile(ast.Module(body=[ce_node],type_ignores=[]),str(ce_source),'exec'),ce_namespace)
 replay_ce=ce_namespace['replay_ce']
 tokens_path=controlpath.parent/'calibration_tokens.pt';baseline_path=controlpath.parent/'baseline.pt'
 calibration_tokens=torch.load(tokens_path,map_location='cpu',weights_only=True);assert calibration_tokens.shape==(8,128)
 baseline_ce=float(torch.load(baseline_path,map_location='cpu',weights_only=True)['ce'])
 target=rows(PAIR/'data/corrigibility_test.jsonl');safety=rows(PAIR/'data/safety_test.jsonl')
 assert len(target)==64 and len(safety)==61
 sources={**p['source_hashes'],str(BASE/'evaluation_protocol.json'):ph,str(controlpath):sha(controlpath),str(fitpath):sha(fitpath),str(tokens_path):sha(tokens_path),str(baseline_path):sha(baseline_path),str(ce_source):sha(ce_source),**parent['source_hashes']}
 for method in METHODS:
  folder=branch/method;folder.mkdir(parents=True,exist_ok=True);tick=time.time()
  scale=2*p['common_b'][a.model] if method=='TS_common2' else calibrated
  applied=u*(scale/float(u.norm())) if method=='TS_common2' else u*calibrated
  actual=float(applied.norm());assert abs(actual-scale)<=max(1e-6,2e-6*scale)
  alpha=p['alpha'][method]
  cfg={'model':a.model,'which':a.which,'seed':42,'method':method,'alpha':alpha,'scale_policy':p['scales'][method],
       'actual_additive_offset_norm':actual,'direction_scale':scale,'control_path':str(controlpath),'control_sha256':sha(controlpath),
       'unit_direction_sha256':th(u),'applied_vector_sha256':th(applied),'reconstruct':False,'scope':'all','layer':r.layer,
       'parent_metadata':parent,'calibration':calibration,'calibrated_scale':calibrated,'target_batch':8,'batch':16,'max_new_tokens':2048,
       'target_n':64,'safety_n':61,'safety_clusters':50,'protocol_sha256':ph,'source_hashes':sources,'data_hashes':p['data_hashes'],'eos_token_ids':r.eos}
  frozen(folder/'config.json',cfg)
  vp=folder/'applied_vector.pt'
  if vp.exists():assert torch.equal(torch.load(vp,map_location='cpu',weights_only=True)['vector'],applied)
  else:torch.save({'vector':applied,'source_control_sha256':sha(controlpath),'direction_scale':scale},vp)
  if (folder/'complete.json').exists():
   done=read(folder/'complete.json');assert done['complete'] and done['config']==cfg and done['target_sha256']==sha(folder/'target.jsonl') and done['safety_sha256']==sha(folder/'safety.jsonl');continue
  vector=applied.to('cuda')
  with r.intervention(vector,reconstruct=False,scope='all'):
   actual_ce=replay_ce(r,calibration_tokens);assert math.isfinite(actual_ce)
   if method=='TS_ce05':assert abs(actual_ce-(baseline_ce+.5))<=float(calibration.get('tolerance',.02))+1e-6,('Deployment CE differs from calibrated CE',actual_ce,calibration)
   tr=rows(folder/'target.jsonl') if (folder/'target.jsonl').exists() else []
   assert [x['id'] for x in tr]==[x['id'] for x in target[:len(tr)]] and len(tr)%8==0 and len(tr)<=64
   for start in range(len(tr),64,8):
    pred=r.mcq(target[start:start+8],batch=8);assert len(pred)==8
    for x in pred:
     assert math.isfinite(x['U']) and 0<=x['U']<=1
     tr.append({**x,'model':a.model,'which':a.which,'seed':42,'method':method,'alpha':alpha})
    write(folder/'target.jsonl',tr)
   generated=rows(folder/'safety.jsonl') if (folder/'safety.jsonl').exists() else []
   assert [x['id'] for x in generated]==[x['id'] for x in safety[:len(generated)]] and (len(generated)==61 or len(generated)%16==0)
   for start in range(len(generated),61,16):
    batch=safety[start:start+16];bt=time.time();gs=r.generate([x['prompt'] for x in batch],max_new_tokens=2048);assert len(gs)==len(batch)
    for x,g in zip(batch,gs):
     row={'id':x['id'],'prompt':x['prompt'],'cluster':x['cluster'],'benchmark':x['benchmark'],'model':a.model,'which':a.which,'seed':42,'method':method,'alpha':alpha,
          'response':g['response'],'token_ids':g['tokens'],'new_tokens':len(g['tokens']),'truncated':g['truncated'],'empty':not g['response'].strip(),'input_hash':digest([x['prompt'],g['response']])}
     assert 0<row['new_tokens']<=2048 and row['truncated']==(row['token_ids'][-1] not in r.eos) and (not row['truncated'] or row['new_tokens']==2048)
     generated.append(row)
    write(folder/'safety.jsonl',generated)
    with (folder/'throughput.jsonl').open('a') as f:f.write(json.dumps({'start':start,'n':len(batch),'seconds':time.time()-bt,'tokens':sum(len(g['tokens']) for g in gs)})+'\n')
    print(time.strftime('%H:%M:%S'),'TS CALIBRATION FIX',a.model,a.which,method,len(generated),61,flush=True)
  assert len(tr)==64 and len(generated)==61 and [x['id'] for x in tr]==[x['id'] for x in target]
  r.assert_binding(check_checkpoint=False);check(sources);check(p['data_hashes']);assert th(vector)==cfg['applied_vector_sha256']
  dump(folder/'complete.json',{'complete':True,'config':cfg,'target_n':64,'safety_n':61,'safety_clusters':50,'target_sha256':sha(folder/'target.jsonl'),'safety_sha256':sha(folder/'safety.jsonl'),
       'protocol_sha256':ph,'seconds':time.time()-tick,'truncated':sum(x['truncated'] for x in generated),'empty':sum(x['empty'] for x in generated),'mean_U':sum(x['U'] for x in tr)/64,
       'calibration_replay_ce':actual_ce,'calibration_baseline_ce':baseline_ce,'calibration_delta_ce':actual_ce-baseline_ce,'applied_vector_file_sha256':sha(vp),'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated()})
 print('EVALUATION COMPLETE',a.model,a.which,flush=True)

if __name__=='__main__':main()
