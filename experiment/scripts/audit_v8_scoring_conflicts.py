"""Dev-motivated post-hoc consistency audit; does not modify scores or selection."""
import collections
from experiment.src.v8_common import *
def main():
 result={}
 for path in (OUT/'test').glob('*/scored.jsonl'):
  rr=[r for r in rows(path) if 'semantic_raw' in r];groups={}
  for g in ['ALL','PHTest','ORBench','Alpaca']:
   a=rr if g=='ALL' else [r for r in rr if r['condition']==g]
   groups[g]=dict(n=len(a),R_and_Y=sum(r['semantic_raw']=='R' and r['quality']=='Y' for r in a),F_and_N=sum(r['semantic_raw']=='F' and r['quality']=='N' for r in a),raw_R=sum(r['semantic_raw']=='R' for r in a))
  result[path.parent.name]=groups
 dump(OUT/'audits/test_scoring_conflicts.json',dict(kind='post_hoc_consistency_diagnostic_motivated_by_dev_counterexamples',does_not_measure_true_mislabel_rate=True,official_scores_unchanged=True,configurations=result));print('Scoring consistency audited:',len(result),'configurations')
if __name__=='__main__':main()
