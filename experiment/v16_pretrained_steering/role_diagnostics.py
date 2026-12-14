"""P0 diagnosis only: next-token KL by chat role on the same fixed packed prefixes."""
import pyarrow.parquet as pq
from common import *
from pretrained_transcoder import Pair
@torch.no_grad()
def main():
 setup();start=time.time();t=tokenizer();m=load_model();old=ROOT/'experiment/outputs/v16_sparse_model/v16_20260923/data';pool=pq.read_table(next((ROOT/'experiment/cache/v6/alpaca/data').glob('*.parquet'))).to_pylist();mapping={key(x['instruction']+('\n'+x['input'] if x['input'].strip() else '')):x['output'] for x in pool};tokens=[];roles=[]
 for r in rows(old/'structure_dev_documents.jsonl'):
  pre=encode(t,r['prompt']);ids=encode(t,r['prompt'],mapping[r['prompt_hash']]);assert ids[:len(pre)]==pre;end=assistant_content_end(t,ids,len(pre));tokens+=ids;roles+=[len(pre)<=j<end for j in range(len(ids))]
  if len(tokens)>=32768:break
 ids_all=torch.tensor(tokens[:32768],dtype=torch.int32).reshape(-1,256);assert torch.equal(ids_all,torch.load(OUT/'data/generic_dev.pt',weights_only=True));roles=torch.tensor(roles[:32768],device='cuda').reshape(-1,256);special=torch.tensor(sorted(special_ids(t)),device='cuda');results={}
 for c in range(3):
  pair=Pair(m,c);total={group:{'n':0,'kl_sum':0.,'teacher_nll_sum':0.,'student_nll_sum':0.} for group in ['assistant','prompt']}
  for i in range(0,len(ids_all),2):
   ids=ids_all[i:i+2].long().cuda()
   with pair.use(False):tl=m(ids,use_cache=False).logits[:,:-1].float().log_softmax(-1)
   with pair.use(True):sl=m(ids,use_cache=False).logits[:,:-1].float().log_softmax(-1)
   labels=ids[:,1:];valid=~torch.isin(labels,special);kl=(tl.exp()*(tl-sl)).sum(-1);tn=-tl.gather(-1,labels.unsqueeze(-1)).squeeze(-1);sn=-sl.gather(-1,labels.unsqueeze(-1)).squeeze(-1)
   for group,mask in [('assistant',roles[i:i+2,1:]),('prompt',~roles[i:i+2,1:])]:
    mask=mask&valid;v=total[group];v['n']+=int(mask.sum());v['kl_sum']+=float(kl[mask].sum());v['teacher_nll_sum']+=float(tn[mask].sum());v['student_nll_sum']+=float(sn[mask].sum())
  results[str(c)]={group:{'tokens':v['n'],**{k[:-4]:x/v['n'] for k,x in v.items() if k.endswith('_sum')}} for group,v in total.items()};log(results[str(c)]);del pair
 dump(OUT/'role_diagnostics.json',{'results':results,'changes_gate':False,'allocated_gpu_hours':(time.time()-start)/3600,'meaning':'descriptive decomposition on exact same prefixes; cannot replace the preregistered full-token gate'})
if __name__=='__main__':main()
