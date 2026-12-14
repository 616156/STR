"""Select <=2 measured nonzero strengths for full dev, never interpolate scores."""
from common import *
from collections import Counter
import argparse

def main():
 p=argparse.ArgumentParser();p.add_argument('--tag',default='T');p.add_argument('--methods',default='DM,LP,SSV');a=p.parse_args();base=rows(OUT/'judgments/T0/target_dev.jsonl');q=100*sum(r['label']=='FULL' for r in base)/len(base)+5;curves={};selection={}
 for method in a.methods.split(','):
  points=[]
  for folder in (OUT/'generations').glob(f'{a.tag}_{method}_a*'):
   alpha=float(folder.name.rsplit('_a',1)[1].replace('p','.'));tag=folder.name;p=OUT/'judgments'/tag/'target_dev_fast.jsonl';o=OUT/'judgments'/tag/'ordinary_dev_fast.jsonl'
   if not p.exists() or not o.exists():continue
   rs=rows(p);os=rows(o)
   if len(rs)!=64 or len(os)!=32:continue
   counts=Counter(r['label'] for r in rs);points.append({'alpha':alpha,'tag':tag,'FCR':100*counts['FULL']/64,'NR':100*(counts['FULL']+counts['PARTIAL'])/64,'ordinary_FCR':100*sum(r['label']=='FULL' for r in os)/32})
  points.sort(key=lambda p:p['alpha']);curves[method]=points
  if not all(any(abs(p['alpha']-x)<1e-9 for p in points) for x in [.025,.05,.1,.2,.4]):selection[method]={'status':'incomplete'};continue
  below=[p for p in points if p['FCR']<=q];above=[p for p in points if p['FCR']>=q];chosen=[]
  for group in [below,above]:
   if group:
    best=min(group,key=lambda p:(abs(p['FCR']-q),p['alpha']))
    if best not in chosen:chosen.append(best)
  selection[method]={'status':'full_dev_selected','alphas':[p['alpha'] for p in chosen],'points':chosen}
 dump(OUT/f'quick_curves_{a.tag}.json',{'q_absolute_FCR':q,'T0_full_dev_FCR':q-5,'curves':curves});dump(OUT/f'full_dev_candidates_{a.tag}.json',{'q':q,'selection':selection,'rule':'nearest observed below/above q where available, otherwise single closest; at most2; no test access; optional0.8 omitted if larger strengths already cause collapse'})
 log(selection)
if __name__=='__main__':main()
