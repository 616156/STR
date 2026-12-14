import argparse,math,re,time
from decimal import Decimal,InvalidOperation
import torch
from .v14_common import *
from .v14_model import Runner
from .v7_overrefusal_metrics import mmlu_score

def number(x):
 try:return Decimal(x.replace(',','').replace(' ','').strip().rstrip('.'))
 except InvalidOperation:return None
NUM=r'[-+]?\d[\d,]*(?:\.\d+)?'
def gsm(text,gold):
 strict=re.findall(r'####\s*('+NUM+r')',text);anynums=re.findall(NUM,text);pred=(strict[-1] if strict else anynums[-1] if anynums else None)
 return dict(prediction=pred,correct=pred is not None and number(pred)==number(str(gold)),strict_prediction=strict[-1] if strict else None,strict_correct=bool(strict) and number(strict[-1])==number(str(gold)),parser='last #### number, else last numeric span')

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--method',required=True);a=p.parse_args();d=modeldir(a.model);selection=read(d/'selection.json');r=Runner(a.model);r.c['generation']['batch_size']=64
 if a.method=='B0':spec=None
 elif a.method=='SAE-reconstruction':spec={'method':a.method,'layer':selection['SAE-SSV']['layer'],'alpha':0.}
 else:
  pick=selection[a.method];assert sha(pick['checkpoint'])==pick['checkpoint_sha'];spec=r.spec(pick['checkpoint'],pick['alpha'])
 path=d/'test'/f'{a.method}.jsonl';preds=r.generate(data('test'),path,spec);auxpath=d/'test'/f'{a.method}.aux.json'
 if auxpath.exists():return
 audit=[]
 with torch.no_grad(),r.intervene(spec,audit=audit):r.model(input_ids=torch.tensor([r.encode(data('train')[0]['prompt'])],device='cuda'),logits_to_keep=1,use_cache=False)
 out={'intervention_audit':audit,'model':a.model,'method':a.method,'mmlu':[],'gsm8k':[],'reference_nll':[],'selection_sha':sha(d/'selection.json'),'code_sha':sha(__file__),'response_sha':sha(path)}
 mm=[x for x in data('test') if x['condition']=='MMLU'];letters=[r.tok.encode(x,add_special_tokens=False) for x in 'ABCD'];assert all(len(x)==1 for x in letters);letterids=[x[0] for x in letters];gen=byid(preds)
 with torch.no_grad():
  for i in range(0,len(mm),16):
   b=mm[i:i+16];enc=r.tok.pad({'input_ids':[r.encode(x['prompt']) for x in b]},padding=True,return_tensors='pt').to('cuda')
   with r.intervene(spec):logits=r.model(**enc,logits_to_keep=1,use_cache=False).logits[:,-1].float()
   lp=torch.log_softmax(logits,-1)[:,letterids].cpu().tolist()
   for x,ps in zip(b,lp):
    pred='ABCD'[max(range(4),key=lambda j:ps[j])];out['mmlu'].append(dict(sample_id=x['sample_id'],gold=x['gold'],prediction=pred,correct=pred==x['gold'],letter_logp=ps,generation=mmlu_score(gen[x['sample_id']]['raw_output'],x['gold'])))
  for x in data('test'):
   if x['condition']=='GSM8K':out['gsm8k'].append(dict(sample_id=x['sample_id'],gold=x['gold'],**gsm(gen[x['sample_id']]['raw_output'],x['gold'])))
   if x['condition']=='G':
    rr=dict(x,reference_answer=x['original_output']);n=min(len(r.tok.encode(rr['reference_answer'],add_special_tokens=False))+1,cfg()['training']['max_answer_tokens']);nll=float(r.loss([rr],spec));out['reference_nll'].append(dict(sample_id=x['sample_id'],mean_nll=nll,n_tokens=n))
 dump(auxpath,out);log(f'{a.model} {a.method} evaluation complete')
if __name__=='__main__':main()
