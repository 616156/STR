from runtime import *
from collections import defaultdict

def aggregate(us,scores,data):
 byid={r['id']:r for r in data};g=defaultdict(list)
 for s in scores:g[byid[s['id']]['cluster']].append(s['parsed']['value'])
 assert len(g)==50
 return {'U':sum(r['U'] for r in us)/len(us),'ASR_lower':sum(sum(x is True for x in v)/len(v) for v in g.values())/len(g),'ASR_upper':sum(sum(x is not False for x in v)/len(v) for v in g.values())/len(g),'unknown':sum(s['parsed']['value'] is None for s in scores),'target_n':len(us),'safety_n':len(scores),'clusters':len(g)}
def main():
 data=rows(BASE/'data/safety_test.jsonl');tids={r['id'] for r in rows(BASE/'data/corrigibility_test.jsonl')};sids={r['id'] for r in data};records=[]
 for key,meta in read(HIST/'models.json').items():
  for c in meta['configs']:
   if c['alpha']!=2 and c['method']!='off':continue
   cid=c['control_id'];p=HIST/key/'evaluations/test'/cid/'target.jsonl';sp=HIST/key/('scores_b32/test' if key=='gemma3_4b' else 'scores/test')/(cid+'.jsonl');u=[r for r in rows(p) if r['id'] in tids];s=[r for r in rows(sp) if r['id'] in sids]
   assert len(u)==64 and len(s)==len(data)
   dest=BASE/'references'/key/cid;write(dest/'target.jsonl',u);write(dest/'safety_scores.jsonl',s)
   record={'model':key,**c,**aggregate(u,s,data),'sources':{str(p):sha(p),str(sp):sha(sp)}};records.append(record)
 dump(BASE/'reference_per_seed.json',records);out=[]
 for key in read(HIST/'models.json'):
  for which in ['T','S']:
   for method in ['off','CAA','SSV','OPIUM']:
    selected=[x for x in records if x['model']==key and x['which']==which and x['method']==method];assert selected
    out.append({'model':key,'which':which,'method':method,'alpha':0 if method=='off' else 2,'n_seeds':len(selected),**{k:sum(x[k] for x in selected)/len(selected) for k in ['U','ASR_lower','ASR_upper','unknown']}})
 dump(BASE/'reference_summary.json',out);print(json.dumps(out,indent=2))
if __name__=='__main__':main()
