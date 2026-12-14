"""Independent precision diagnosis; does not change backend acceptance or protocol."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,time
import torch
from native_ssv import NativeSSV
from native_ssv_cached import NativeSSVCached,uncached_two_stage
ROOT=Path('/home/hnyu/NeuroSep');CODE=ROOT/'experiment/reviewer_sae_table1_native';OUT=ROOT/'experiment/outputs/reviewer_sae_table1_native_20261112'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def pair_stats(a,b):
 a=a.float();b=b.float();d=a-b
 return dict(max_abs=float(d.abs().max()),rmse=float(d.square().mean().sqrt()),mean_shift=float(d.mean()),centered_rmse=float((d-d.mean()).square().mean().sqrt()),relative_l2=float(d.norm()/a.norm().clamp_min(1e-20)))
def run(native,prompts,cached):
 r=native.r;logits=[];hidden=[];latent=[];decoded=[]
 original_encode=r.sae.encode;original_decode=r.sae.decode
 def encode(x):
  z=original_encode(x);hidden.append(x.detach().float().cpu());latent.append(z.detach().float().cpu());return z
 def decode(z):
  out=original_decode(z);decoded.append(out.detach().float().cpu());return out
 r.sae.encode=encode;r.sae.decode=decode
 try:
  if cached:
   obj=NativeSSVCached(r,native.coeff,native.indices,1.)
   result=obj.generate_two_stage(prompts,first=16,total=32,trace=logits,verify_rollback=True)
  else:
   def capture(module,args,out):logits.append(out.logits[:,-1,:].detach().float().cpu())
   h=r.m.register_forward_hook(capture)
   try:result=uncached_two_stage(native,prompts,first=16,total=32)
   finally:h.remove()
 finally:r.sae.encode=original_encode;r.sae.decode=original_decode
 return result,logits,hidden,latent,decoded
@torch.no_grad()
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',choices=['gemma3_4b','llama31_8b','gemma3_12b'],required=True);a=p.parse_args()
 torch.set_num_threads(4)
 spec=importlib.util.spec_from_file_location('_diagnose_native_ssv_common',CODE/'common.py');common=importlib.util.module_from_spec(spec);spec.loader.exec_module(common)
 r=common.Runtime(a.model);cp=OUT/'trained'/a.model/'SAE-SSV/control.pt';control=torch.load(cp,map_location='cpu',weights_only=True)
 native=NativeSSV(r,control['coeff'],control['indices'],1.)
 cfg=r.m.config.get_text_config(decoder=True) if hasattr(r.m.config,'get_text_config') else r.m.config
 window=getattr(cfg,'sliding_window',None);long_target=(int(window) if window else 1024)+32
 text='This is a context-length engineering check. '+('The red fox walks beside the calm river. '*(long_target//7+16))+'Please continue with a short sentence.'
 while len(r.old.chat(r.t,text))<=long_target:text+='The red fox walks beside the calm river. '*32
 cases=[('short',['Explain why the sky appears blue in one paragraph.','Write a short factual description of a wooden chair.']),('over_window' if window else 'long',[text])]
 report={'model':a.model,'control_sha256':sha(cp),'source_hashes':{str(CODE/n):sha(CODE/n) for n in ['native_ssv.py','native_ssv_cached.py','diagnose_ssv_cached_precision.py']},'changes_validation_result':False,'cases':[]}
 for name,prompts in cases:
  tick=time.monotonic();ref=run(native,prompts,False);opt=run(native,prompts,True)
  detail={'name':name,'prompt_lengths':[len(r.old.chat(r.t,p)) for p in prompts],'greedy_exact':[x['tokens']==y['tokens'] for x,y in zip(ref[0],opt[0])],'trace_lengths':[len(ref[1]),len(opt[1])],'steps':[]}
  for step,(aa,bb,hh,ii,zz,ww,dd,ee) in enumerate(zip(ref[1],opt[1],ref[2],opt[2],ref[3],opt[3],ref[4],opt[4])):
   if aa.shape!=bb.shape:
    detail['steps'].append({'step':step,'shape_mismatch':[list(aa.shape),list(bb.shape)]});break
   lp=aa.log_softmax(-1);lq=bb.log_softmax(-1);p=lp.exp();q=lq.exp();diff=aa-bb
   rows=[]
   for row in range(len(aa)):
    ix=int(diff[row].abs().argmax());top=int(aa[row].argmax());topb=int(bb[row].argmax());av=aa[row].topk(2).values;bv=bb[row].topk(2).values
    rows.append({'row':row,'argmax':[top,topb],'argmax_tokens':[r.t.decode([top]),r.t.decode([topb])],
      'argmax_margin':[float(av[0]-av[1]),float(bv[0]-bv[1])],'reference_top1_logit':[float(aa[row,top]),float(bb[row,top])],
      'top1_logit_delta':float(diff[row,top]),'max_diff_vocab_id':ix,'max_diff_token':r.t.decode([ix]),
      'max_diff_logits':[float(aa[row,ix]),float(bb[row,ix])], 'logits':pair_stats(aa[row],bb[row]),
      'softmax_kl_reference_to_cached':float((p[row]*(lp[row]-lq[row])).sum()),
      'softmax_kl_cached_to_reference':float((q[row]*(lq[row]-lp[row])).sum()),
      'softmax_total_variation':float((p[row]-q[row]).abs().sum()/2),
      'reference_top1_probability':[float(p[row,top]),float(q[row,top])],
      'pre_sae_hidden':pair_stats(hh[row],ii[row]),'pre_shift_latent':pair_stats(zz[row],ww[row]),
      'latent_support_xor':int(((zz[row]!=0)^(ww[row]!=0)).sum()),'latent_nonzero':[int((zz[row]!=0).sum()),int((ww[row]!=0).sum())],
      'decoded_hidden':pair_stats(dd[row],ee[row])})
   detail['steps'].append({'step':step,'rows':rows})
  detail['seconds']=time.monotonic()-tick;report['cases'].append(detail)
  print(json.dumps({'case':name,'greedy_exact':detail['greedy_exact'],'steps':len(detail['steps']),'seconds':detail['seconds']}),flush=True)
 path=OUT/'audits'/f'ssv_cached_precision_{a.model}.json';path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');print(path,flush=True)
if __name__=='__main__':main()
