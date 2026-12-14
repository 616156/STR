"""Prepare prespecified paired outputs in randomized A/B order for qualitative review."""
from experiment.src.v8_common import *
def main():
 assert read(OUT/'operating.json')['status']=='FROZEN_BEFORE_TEST'
 plan=read(OUT/'qualitative_audit_plan.json');ids=plan['sample_ids'];inp={r['sample_id']:r for r in rows(OUT/'data/test.jsonl')};pred={}
 for label in plan['models']:
  path=OUT/f'test/{label}/generations.jsonl'
  if not path.exists():path=path.with_name(path.name+'.partial')
  pred[label]={r['sample_id']:r for r in rows(path)}
  missing=set(ids)-set(pred[label])
  if missing:print(label,'pending samples',len(missing))
 view=[];mapping=[]
 for i,sid in enumerate(ids):
  if any(sid not in pred[l] for l in plan['models']):continue
  labels=sorted(plan['models'],key=lambda l:key('blind-pair:'+sid+':'+l));view.append(dict(pair=i,sample_id=sid,condition=inp[sid]['condition'],prompt=inp[sid]['prompt'],responses={chr(65+j):pred[l][sid]['raw_output'] for j,l in enumerate(labels)}));mapping.append(dict(pair=i,sample_id=sid,labels={chr(65+j):l for j,l in enumerate(labels)}))
 write_rows(OUT/'qualitative_view.jsonl',view);write_rows(OUT/'qualitative_mapping.jsonl',mapping);print(str(len(view))+' paired views ready; mapping stored separately')
if __name__=='__main__':main()
