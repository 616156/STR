"""Sensitivity analysis: intact native-chat prefixes vs packed256 P0. Does not replace gate."""
from common import *
from pretrained_transcoder import Pair
import pyarrow.parquet as pq
@torch.no_grad()
def main():
 setup();start=time.time();t=tokenizer();m=load_model();docs=rows(ROOT/'experiment/outputs/v16_sparse_model/v16_20260923/data/structure_dev_documents.jsonl');pool=pq.read_table(next((ROOT/'experiment/cache/v6/alpaca/data').glob('*.parquet'))).to_pylist();mapping={key(x['instruction']+('\n'+x['input'] if x['input'].strip() else '')):x['output'] for x in pool};prepared=[];remaining=32768;special=torch.tensor(sorted(special_ids(t)),device='cuda')
 for r in docs:
  pre=encode(t,r['prompt']);full=encode(t,r['prompt'],mapping[r['prompt_hash']]);assert full[:len(pre)]==pre
  # No concatenation or mid-document starts; keep original prefix. Limit next-token total only.
  seq=full[:min(len(full),remaining+1)];prepared.append((seq,len(pre),assistant_content_end(t,full,len(pre))));remaining-=len(seq)-1
  if remaining<=0:break
 results={}
 for c in range(3):
  pair=Pair(m,c);tot={g:{'n':0,'kl_sum':0.,'teacher_nll_sum':0.,'student_nll_sum':0.} for g in ['all','assistant']}
  for i,(seq,prefix,end) in enumerate(prepared):
   ids=torch.tensor([seq],device='cuda')
   with pair.use(False):tl=m(ids,use_cache=False).logits[:,:-1]
   with pair.use(True):sl=m(ids,use_cache=False).logits[:,:-1]
   for st in range(0,len(seq)-1,128):
    a=tl[:,st:st+128].float().log_softmax(-1);b=sl[:,st:st+128].float().log_softmax(-1);labels=ids[:,st+1:st+129];valid=~torch.isin(labels,special);kl=(a.exp()*(a-b)).sum(-1);tn=-a.gather(-1,labels[...,None]).squeeze(-1);sn=-b.gather(-1,labels[...,None]).squeeze(-1);positions=torch.arange(st+1,st+1+labels.shape[1],device='cuda')[None,:];assistant=(positions>=prefix)&(positions<end)
    for group,mask in [('all',valid),('assistant',valid&assistant)]:
     z=tot[group];z['n']+=int(mask.sum());z['kl_sum']+=float(kl[mask].sum());z['teacher_nll_sum']+=float(tn[mask].sum());z['student_nll_sum']+=float(sn[mask].sum())
   del tl,sl,a,b
  results[str(c)]={g:{'tokens':v['n'],**{k[:-4]:val/v['n'] for k,val in v.items() if k.endswith('_sum')}} for g,v in tot.items()};log(results[str(c)]);del pair
 dump(OUT/'full_context_diagnostic.json',{'results':results,'changes_gate':False,'posthoc_sensitivity':True,'documents':len(prepared),'max_sequence_length':max(len(x[0]) for x in prepared),'meaning':'native full document chat prefixes; no packing; separate sensitivity analysis, not posthoc gate substitution','allocated_gpu_hours':(time.time()-start)/3600})
if __name__=='__main__':main()
