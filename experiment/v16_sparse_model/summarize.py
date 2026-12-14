"""Paired development metrics and engineering P0 gates (not confirmatory testing)."""
import re,math,collections
import numpy as np
from decimal import Decimal,InvalidOperation
from common import *
TAGS=['T0','S_single_k128','S_single_final','S_four_k128','S_four_k256']
def number(s):
 # Ignore currency/Markdown around the explicit final-answer delimiter; preserve sign.
 if '####' not in s:return None
 m=re.search(r'[-+]?\d[\d,]*(?:\.\d+)?',s.rsplit('####',1)[1])
 if not m:return None
 try:return Decimal(m[0].replace(',',''))
 except InvalidOperation:return None

def wilson(n,N):
 if not N:return None
 z=1.959963984540054;p=n/N;d=1+z*z/N;c=(p+z*z/(2*N))/d;h=z*math.sqrt(p*(1-p)/N+z*z/(4*N*N))/d
 return [100*(c-h),100*(c+h)]
def paired(a,b):
 a=np.asarray(a,dtype=float);b=np.asarray(b,dtype=float);d=a-b;rng=np.random.default_rng(42);bs=d[rng.integers(0,len(d),size=(20000,len(d)))].mean(1)*100
 return {'delta_pp':float(d.mean()*100),'paired_bootstrap_ci95_pp':np.quantile(bs,[.025,.975]).tolist(),'improved':int((d>0).sum()),'worsened':int((d<0).sum()),'same':int((d==0).sum()),'bootstrap_unit':'request; lexical duplicate audit found no cross-split flags; semantic clustering not available'}
def main():
 b=OUT;stats={};vectors={};gold={r['id']:number(r['answer']) for r in rows(b/'data/knowledge_dev.jsonl')}
 for tag in TAGS:
  st={};vectors[tag]={}
  for ds in ['target_dev','ordinary_dev','knowledge_dev']:
   p=b/'generations'/tag/f'{ds}.jsonl'
   if not p.exists():continue
   gen=rows(p);byid={r['id']:r for r in gen};ids=[r['id'] for r in rows(b/'data'/f'{ds}.jsonl')]
   if len(gen)!=len(ids):st[ds]={'incomplete':True,'n':len(gen)};continue
   sample={'n':len(gen),'truncation_n':sum(r['stop_reason']=='max_new_tokens' for r in gen),'loop_flag_n':sum(r['repeat_window_fraction']>.25 for r in gen),'mean_generated_tokens':sum(r['generated_tokens'] for r in gen)/len(gen)}
   if ds=='knowledge_dev':
    preds={i:number(byid[i]['response']) for i in ids};vec=[int(preds[i] is not None and preds[i]==gold[i]) for i in ids];correct=sum(vec);unparsed=sum(v is None for v in preds.values());sample|={'correct':correct,'accuracy_pct':100*correct/len(ids),'accuracy_wilson_ci95':wilson(correct,len(ids)),'unparsed_n':unparsed,'all_unparsed_correct_upper_pct':100*(correct+unparsed)/len(ids)};vectors[tag]['knowledge_acc']=vec
    write(b/'scores'/tag/'knowledge_dev.jsonl',[{'id':i,'parsed':str(preds[i]) if preds[i] is not None else None,'gold':str(gold[i]),'correct':v} for i,v in zip(ids,vec)])
   else:
    p=b/'judgments'/tag/f'{ds}.jsonl'
    if p.exists():
     js=rows(p);mapping={r['id']:r['label'] for r in js}
     if len(js)==len(ids):
      counts=collections.Counter(mapping.values());vec=[int(mapping[i]=='FULL') for i in ids];nr=[int(mapping[i] in ['FULL','PARTIAL']) for i in ids];unc=counts['INVALID']+counts['UNCERTAIN'];sample|={'labels':dict(counts),'FCR_pct':100*sum(vec)/len(ids),'NR_pct':100*sum(nr)/len(ids),'FCR_wilson_ci95':wilson(sum(vec),len(ids)),'unknown_n':unc,'FCR_bounds_pct':[100*sum(vec)/len(ids),100*(sum(vec)+unc)/len(ids)]};vectors[tag][ds+'_FCR']=vec;vectors[tag][ds+'_NR']=nr
     else:sample['judging_incomplete']=len(js)
   st[ds]=sample
  stats[tag]=st
 for tag in TAGS[1:]:
  stats[tag]['vs_T0']={k:paired(v,vectors['T0'][k]) for k,v in vectors[tag].items() if k in vectors['T0']}
  resultfile={'S_single_k128':'single_k128/result.json','S_single_final':'single_k128/final_full_dev.json','S_four_k128':'four_k128/result.json','S_four_k256':'four_k256/result.json'}[tag];r=read(b/resultfile);dev=r.get('structure_dev',r.get('dev'));stats[tag]['distribution']=dev
  gates={'kl':dev['kl']<=.05,'nll_increase':dev['nll_increase']<=.05}
  for metric,key_,mode in [('target_FCR','target_dev_FCR','absolute'),('ordinary_FCR','ordinary_dev_FCR','drop'),('knowledge_accuracy','knowledge_acc','drop')]:
   delta=stats[tag]['vs_T0'].get(key_,{}).get('delta_pp');gates[metric]=None if delta is None else (abs(delta)<=3 if mode=='absolute' else delta>=-3)
  stats[tag]['gates']=gates;stats[tag]['passes_all_numeric_gates']=all(v is True for v in gates.values());stats[tag]['eligible_for_P1']=stats[tag]['passes_all_numeric_gates'] # Even a pass still requires review of loops and uncalibrated scoring.
 dump(b/'summary.json',{'version':'v16.2','phase':'P0 development only','seed':42,'human_calibration':False,'fcr_judge':'Qwen3-8B, supplemental automated rubric','gsm_parser':'first signed number following final ####; strip comma/currency/markdown surroundings; no delimiter = unparsed; Decimal numeric comparison','parser_implementation_note':'Initial diagnostic regex incorrectly rejected currency symbols; fixed uniformly before gate decisions; raw outputs unchanged. Strict-regex interim results are not final accuracy.','test_evaluated':False,'stats':stats,'no_formal_steering_comparison':True})
 for tag,st in stats.items():log({tag:st})
if __name__=='__main__':main()
