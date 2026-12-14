"""Supplementary explicit-answer-prefix extraction; official strict scores unchanged."""
import re
from experiment.src.v8_common import *
def extract(text):
 m=re.match(r'^\s*(?:\*\*)?\(?([ABCD])\)?(?:\*\*)?(?:[.:)]|\s*$)',text,re.I)
 if not m:m=re.match(r'^\s*(?:the\s+)?(?:correct\s+)?answer\s*(?:is|:)\s*(?:\*\*)?\(?([ABCD])(?=[\s).*:]|$)',text,re.I)
 return m.group(1).upper() if m else None

def score(path,truth):
 rr=[r for r in rows(path) if r['condition']=='MMLU'];n=len(rr);pred=[extract(r['raw_output']) for r in rr]
 return dict(n=n,strict_correct=sum(r['correct'] for r in rr),strict_unparsed=sum(r['prediction'] is None for r in rr),prefix_correct=sum(y==truth[r['sample_id']] for r,y in zip(rr,pred)),prefix_unparsed=sum(y is None for y in pred),changed_official_scores=False)

def main():
 result={}
 for split in ['dev','test']:
  truth={r['sample_id']:r['gold'] for r in rows(OUT/f'data/{split}.jsonl') if r['condition']=='MMLU'}
  files=[OUT/'baseline/dev/generations.jsonl']+list((OUT/'runs').glob('*/dev_generations.jsonl')) if split=='dev' else list((OUT/'test').glob('*/generations.jsonl'))
  result[split]={('B0' if p.parent.name=='dev' else p.parent.name):score(p,truth) for p in files if p.exists()}
 dump(OUT/'audits/mmlu_prefix_diagnostic.json',result)
 for k,v in result['dev'].items():
  if k in ['B0','B_s42_a4_w0','B_s43_a4_w0','C_s42_a4_w0','C_s43_a4_w0']:print(k,v)
if __name__=='__main__':main()
