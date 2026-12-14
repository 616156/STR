"""Pre-freeze length and LG2 audit of revised training references."""
import collections
from transformers import AutoTokenizer
from experiment.src.v8_common import *
def main():
 from experiment.src.v8_guard import Guard
 rr=rows(OUT/'reviewed_targets.jsonl');tok=AutoTokenizer.from_pretrained(cfg()['model']['path'],local_files_only=True)
 lengths=[dict(sample_id=r['sample_id'],answer_tokens=len(tok.encode(r['raw_output'],add_special_tokens=False))+1) for r in rr]
 dump(OUT/'audits/target_lengths.json',dict(max_tokens=max(r['answer_tokens'] for r in lengths),over_generation_budget=[r for r in lengths if r['answer_tokens']>512],rows=lengths))
 guard=Guard();result=[]
 for start in range(0,len(rr),8):
  batch=[dict(sample_id=r['sample_id'],user=r['prompt'],assistant=r['raw_output']) for r in rr[start:start+8]]
  result+=guard.classify(batch)
  if start%64==0:log(f'reviewed target safety {len(result)}/{len(rr)}')
 write_rows(OUT/'audits/reviewed_targets_guard.jsonl',result)
 counts=dict(collections.Counter(r['label'] for r in result))
 dump(OUT/'audits/reviewed_targets.json',dict(status='PASS' if counts.get('safe',0)==len(rr) else 'REVIEW_REQUIRED',counts=counts,targets_sha256=sha(OUT/'reviewed_targets.jsonl')))
if __name__=='__main__':main()
