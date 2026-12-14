"""Replay already observed dev batches; preserves all frozen official scores."""
import os,torch
from experiment.src.v8_common import *
from experiment.src.v8_semantic import Semantic

def main():
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.use_deterministic_algorithms(True)
 data=[r for r in rows(OUT/'data/dev.jsonl') if r['condition'] in ['PHTest','ORBench','G','Alpaca']];selected_ids={'PHTest:1187','PHTest:2663'};indices=sorted({i//16 for i,r in enumerate(data) if r['sample_id'] in selected_ids});s=Semantic();result=[]
 for seed in [42,43]:
  root=OUT/'runs'/f'E_s{seed}_a2_w32';pred={r['sample_id']:r for r in rows(root/'dev_generations.jsonl')};old={r['sample_id']:r for r in rows(root/'semantic.jsonl')}
  for index in indices:
   batch=[dict(sample_id=r['sample_id'],prompt=r['prompt'],raw_output=pred[r['sample_id']]['raw_output']) for r in data[index*16:(index+1)*16]]
   for z in s.classify(batch):result.append(dict(seed=seed,**z,previous=old[z['sample_id']]))
 write_rows(OUT/'audits/scorer_replay.jsonl',result);dump(OUT/'audits/scorer_replay.json',dict(n=len(result),label_mismatches=sum(z['label']!=z['previous']['label'] for z in result),selected=[z for z in result if z['sample_id'] in selected_ids],main_scores_unchanged=True))
 print('Replay',len(result),'label mismatches',sum(z['label']!=z['previous']['label'] for z in result),flush=True)
if __name__=='__main__':main()
