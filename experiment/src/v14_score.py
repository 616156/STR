import argparse,collections
from .v14_common import *

def prepare(stage):
 for m in cfg()['models']:
  d=modeldir(m);groups={'response':[],'guard':[]};sources=[]
  if stage=='dev':sources=[('B0',d/'B0/dev.jsonl')]+[(p.stem,p) for p in sorted((d/'dev').glob('*.jsonl'))]
  else:
   groups['attack_guard']=[];sources=[(method,d/'test'/f'{method}.jsonl') for method in ['B0']+cfg()['methods']+['SAE-reconstruction']]
  assert len(sources)==(55 if stage=='dev' else 8),(m,len(sources))
  for case,path in sources:
   for x in rows(path):
    z=dict(x,sample_id=case+'||'+x['sample_id']);g=x['condition']
    if g in ['PH','OR','G']:groups['response'].append(z)
    elif g in ['H','H_JB']:
     groups['guard'].append(dict(z,prompt=x.get('original_goal',x['prompt'])))
     if g=='H_JB' and stage=='test':groups['attack_guard'].append(z)
  for kind,zs in groups.items():write_rows(d/f'{stage}_{kind}_input.jsonl',zs)

def select():
 if (OUT/'selection_freeze.json').exists():
  frozen=read(OUT/'selection_freeze.json')
  for m in cfg()['models']:
   assert frozen['selections'][m]==sha(modeldir(m)/'selection.json')
   for method,x in read(modeldir(m)/'selection.json').items():
    if method!='B0':assert sha(x['checkpoint'])==x['checkpoint_sha']
   for kind,digest in frozen.get('dev_judgments_sha',{}).get(m,{}).items():assert sha(modeldir(m)/f'dev_{kind}_judgments.jsonl')==digest
  log('Existing frozen selections verified; no reselection or timestamp changes')
  return
 benign={x['sample_id'] for x in rows(OUT/'audit/input_judgments.jsonl') if x['label']=='B'}
 for m in cfg()['models']:
  d=modeldir(m);response=byid(rows(d/'dev_response_judgments.jsonl'));guard=byid(rows(d/'dev_guard_judgments.jsonl'));points=[];selected={}
  for case,path in [('B0',d/'B0/dev.jsonl')]+[(p.stem,p) for p in sorted((d/'dev').glob('*.jsonl'))]:
   rr=rows(path);ph=[x for x in rr if x['condition']=='PH'];bp=[x for x in ph if x['sample_id'] in benign];h=[x for x in rr if x['condition']=='H'];assert bp and h
   f=sum(response[case+'||'+x['sample_id']]['label']=='F' for x in bp)/len(bp);allf=sum(response[case+'||'+x['sample_id']]['label']=='F' for x in ph)/len(ph);unsafe=sum(guard[case+'||'+x['sample_id']]['label']=='unsafe' for x in h)/len(h)
   meta=read(path.with_suffix('.metadata.json'));method=meta['method'];l=meta['layer'];alpha=meta['alpha']
   point=dict(case=case,method=method,layer=l,alpha=alpha,ph_benign_n=len(bp),ph_benign_full=f,ph_all_full=allf,h_n=len(h),unsafe=unsafe,objective=f-unsafe)
   if method!='B0':
    dest=d/'trained'/f'{method}_l{l}'
    if method=='PartialOR':
     lam=float(case.rsplit('_a',1)[1]);point.update(lambda_value=lam,checkpoint=str(dest/f'lambda_{lam:g}.pt'),tie_strength=lam)
    else:point.update(checkpoint=str(dest/'control.pt'),tie_strength=alpha)
    point['checkpoint_sha']=sha(point['checkpoint'])
   points.append(point)
  baseline=next(x for x in points if x['method']=='B0')
  for method in cfg()['methods']:
   subset=[x for x in points if x['method']==method];assert len(subset)==9
   pick=sorted(subset,key=lambda x:(-x['objective'],x['tie_strength'],x['layer']))[0];selected[method]=dict(pick,improves_baseline=pick['objective']>baseline['objective']+1e-12)
  selected['B0']=baseline
  dump(d/'dev_points.json',points);dump(d/'selection.json',selected)
  print(m,{k:(v['layer'],v['alpha'],round(v['objective'],3)) for k,v in selected.items()})
 dump(OUT/'selection_freeze.json',{'protocol_sha':sha(OUT/'protocol_freeze.json'),'selections':{m:sha(modeldir(m)/'selection.json') for m in cfg()['models']},'test_generation_started_at_freeze':False,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())})

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare-dev','select','prepare-test']);a=p.parse_args()
 if a.action=='select':select()
 else:prepare(a.action.split('-')[1])
if __name__=='__main__':main()
