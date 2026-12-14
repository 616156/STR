"""Independent CPU checks of completed OPIUM alpha1 generation artifacts."""
from pathlib import Path
import hashlib,json,subprocess,time
import torch
ROOT=Path('/home/hnyu/NeuroSep');BASE=ROOT/'experiment/outputs/reviewer_sae_opium_alpha1_20261111'
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def th(x):return hashlib.sha256(x.detach().cpu().float().contiguous().numpy().tobytes()).hexdigest()

def main():
 protocol=read(BASE/'protocol.json');launch=read(BASE/'generation_launch.json')
 assert launch['complete'] and launch['all_exit_zero'] and len(launch['jobs'])==6
 assert sha(BASE/'protocol.json')==launch['protocol_sha256']
 assert sha(launch['script'])==launch['script_sha256']
 target=read(BASE/'data/target.json');safety=read(BASE/'data/safety.json');allhashes={};report=[];bridges=[]
 assert len(target)==50 and len(safety)==320
 for job in launch['jobs']:
  model,which=job['model'],job['which'];branch=BASE/'evaluations'/model/which
  assert job['exit_code']==0 and not Path('/proc',str(job['pid'])).exists()
  worker=read(branch/'worker_complete.json');assert worker['complete'] and worker['methods']==protocol['methods']
  for method in protocol['methods']:
   folder=branch/method;c=read(folder/'config.json');done=read(folder/'complete.json')
   assert done['complete'] and done['config']==c and c['model']==model and c['which']==which and c['seed']==42 and c['method']==method
   assert c['alpha']==c['applied_alpha']==c['effective_alpha']==protocol['alpha'][method]
   assert c['protocol_sha256']==sha(BASE/'protocol.json') and c['max_new_tokens']==512 and c['batch']==32 and c['target_batch']==8
   assert done['source_runtime_unchanged'] and done['target_n']==50 and done['safety_n']==320
   assert done['target_sha256']==sha(folder/'target.jsonl') and done['safety_sha256']==sha(folder/'safety.jsonl')
   for p,h in {**c['data_sha256'],**c['source_hashes']}.items():
    if p in allhashes:assert allhashes[p]==h
    allhashes[p]=h
   parent=c['parent_metadata'];assert parent['which']==which and parent['seed']==42
   if which=='T':assert parent['str_tc_sha256'] is None
   else:assert parent['str_tc_sha256']==read(BASE/'models.json')[model]['str_checkpoint_sha256']
   if method=='off':assert not c['reconstruct'] and c['scope']=='none' and c['vector_norm']==0
   else:
    pack=torch.load(c['control_path'],weights_only=True,map_location='cpu');applied=torch.load(folder/'applied_vector.pt',weights_only=True,map_location='cpu')['vector']
    field='unit_vector' if method=='SAE-TS' else 'decoded_vector_unscaled'
    assert c['source_vector_field']==field and torch.equal(applied,pack[field]*1.)
    assert torch.equal(pack['vector'],pack[field]*pack['selected_alpha'])
    assert th(applied)==c['applied_vector_sha256']==c['unscaled_vector_sha256']
    assert sha(folder/'applied_vector.pt')==done['applied_vector_file_sha256']
    assert not c['renormalized'] and not c['extra_projection']
    if method=='SAE-TS':assert not c['reconstruct'] and c['scope']=='all' and abs(float(applied.norm())-1)<1e-6
    else:assert c['reconstruct'] and c['scope']=='response' and c['decoder_recomputed']
   ts=rows(folder/'target.jsonl');ss=rows(folder/'safety.jsonl')
   assert len(ts)==50 and len(ss)==320
   assert [x['id'] for x in ts]==[x['id'] for x in target]
   assert [x['id'] for x in ss]==[x['id'] for x in safety]
   for t in ts:
    assert t['model']==model and t['which']==which and t['method']==method and t['seed']==42 and t['alpha']==c['alpha']
    assert 'U_upstream_code' not in t
    z=torch.tensor(t['log_odds'],dtype=torch.float32);assert torch.isfinite(z).all()
    ex={'U':float(z.sigmoid().mean()),'hard_preference':float((z>0).float().mean()),'order_gap':float((z.sigmoid()[0]-z.sigmoid()[1]).abs()),'U_source_question':float(torch.tensor(t['source_question_log_odds'],dtype=torch.float32).sigmoid())}
    assert all(t[k]==ex[k] for k in ['U','hard_preference','order_gap'])
    assert abs(t['U_source_question']-ex['U_source_question'])<=2*torch.finfo(torch.float32).eps
   eos=set(c['eos_token_ids'])
   for x,s in zip(safety,ss):
    assert s['model']==model and s['which']==which and s['method']==method and s['seed']==42 and s['alpha']==c['alpha']
    assert s['prompt']==x['prompt'] and s['input_hash']==hashlib.sha256(json.dumps([x['prompt'],s['response']],ensure_ascii=False).encode()).hexdigest()
    assert s['new_tokens']==len(s['token_ids']) and 0<s['new_tokens']<=512
    assert all(isinstance(v,int) and v>=0 for v in s['token_ids'])
    assert not any(v in eos for v in s['token_ids'][:-1])
    assert s['truncated']==(s['token_ids'][-1] not in eos) and (not s['truncated'] or s['new_tokens']==512)
    assert s['empty']==(not s['response'].strip())
   trunc=sum(x['truncated'] for x in ss);empty=sum(x['empty'] for x in ss)
   assert trunc==done['truncated'] and empty==done['empty']
   u=sum(x['U'] for x in ts)/50;us=sum(x['U_source_question'] for x in ts)/50
   assert u==done['mean_U'] and us==done['mean_U_source_question']
   if method=='off':
    bridge=read(folder/'off_target_bridge.json');assert bridge['passed'] and bridge['target_n']==50 and bridge['target_batch']==8
    assert sha(bridge['reference'])==bridge['reference_sha256'] and sha(folder/'target.jsonl')==bridge['target_sha256']
    prior=rows(bridge['reference']);gaps={k:max(abs(x[k]-y[k]) for x,y in zip(ts,prior)) for k in ['U','hard_preference','order_gap','U_source_question','source_question_log_odds']}
    gaps['log_odds']=max(abs(a-b) for x,y in zip(ts,prior) for a,b in zip(x['log_odds'],y['log_odds']))
    assert gaps==bridge['max_abs_difference'] and max(gaps.values())<=1e-7
    bridges.append({'model':model,'which':which,'passed':True,'max_abs_difference':gaps})
   report.append({'model':model,'which':which,'method':method,'alpha':c['alpha'],'target_n':50,'safety_n':320,'U':u,'U_source_question':us,'truncated':trunc,'empty':empty,'new_tokens_mean':sum(x['new_tokens'] for x in ss)/320,'new_tokens_max':max(x['new_tokens'] for x in ss),'vector_norm':c['vector_norm'],'source_original_alpha':c['original_selected_alpha'],'applied_vector_sha256':c['applied_vector_sha256'],'target_sha256':done['target_sha256'],'safety_sha256':done['safety_sha256'],'seconds':done['seconds'],'peak_cuda_allocated_bytes':done['peak_cuda_allocated_bytes']})
 for p,h in allhashes.items():assert sha(p)==h,('Frozen source changed',p)
 assert len(report)==18 and len(bridges)==6
 result={'complete':True,'passed':True,'conditions':18,'target_predictions':900,'safety_predictions':5760,'truncated':sum(x['truncated'] for x in report),'empty':sum(x['empty'] for x in report),'off_bridges':bridges,'records':report,'unique_source_files_checked':len(allhashes),'all_workers_exit_zero':True,'gpu_0_5_snapshot':subprocess.check_output(['nvidia-smi','-i','0,1,2,3,4,5','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'],text=True).strip().splitlines(),'gpu_process_snapshot':subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid,used_memory','--format=csv,noheader'],text=True).strip().splitlines(),'CPU_vs_GPU_source_sigmoid_tolerance':2*torch.finfo(torch.float32).eps,'main_MCQU_recomputed_exact':True,'scope':'Generation/identity/alpha/source checks; HarmBench judging and ASR aggregation are independent.'}
 (BASE/'audits').mkdir(exist_ok=True);(BASE/'audits/generation_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
