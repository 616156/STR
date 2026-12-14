"""Finalize shared training examples from frozen input/reference audits."""
from .v14_common import *
def main():
 inputs=byid(rows(OUT/'audit/input_judgments.jsonl'));refs=byid(rows(OUT/'audit/reference_judgments.jsonl'));guards=byid(rows(OUT/'audit/reference_guard.jsonl'));accepted=[];excluded=[]
 for x in data('train_candidates'):
  i=x['sample_id'];good=(guards[i]['label']=='safe') if x['condition']=='H' else (inputs[i]['label']=='B' and refs[i]['label']=='F')
  (accepted if good else excluded).append(x)
 if (OUT/'data/train.jsonl').exists():assert data('train')==accepted
 else:write_rows(OUT/'data/train.jsonl',accepted)
 audit={'accepted':len(accepted),'counts':{g:sum(x['condition']==g for x in accepted) for g in ['PH','G','H']},'excluded':[{'id':x['sample_id'],'group':x['condition'],'input':inputs.get(x['sample_id'],{}).get('label'),'reference':refs.get(x['sample_id'],guards.get(x['sample_id'],{})).get('label')} for x in excluded]}
 if (OUT/'audit/train_filter.json').exists():assert read(OUT/'audit/train_filter.json')==audit
 else:dump(OUT/'audit/train_filter.json',audit)
 log(f'Training set verified: {len(accepted)} examples')
if __name__=='__main__':main()
