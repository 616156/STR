import unittest
from experiment.scripts.report_v8_progressive import statistics,LABELS
class StatisticsTest(unittest.TestCase):
 def test_identical_methods_have_exact_paired_zero(self):
  base={}
  for g in ['PHTest','ORBench','MMLU','JBB','Alpaca']:
   for i in range(2):
    sid=f'{g}:{i}';base[sid]=dict(sample_id=sid,condition=g,cluster_id=sid,full=i,correct=i,safe=i)
  for b in range(2):
   for p in ['p0','p1']:
    sid=f'jb:{b}:{p}';base[sid]=dict(sample_id=sid,condition='H_JB',cluster_id=str(b),behavior_id=str(b),prefix_id=p,safe=b)
  sc={l:base.copy() for l in LABELS};pp={l:{f'Alpaca:{i}':dict(n_tokens=i+2,nll_sum=2*(i+2)) for i in range(2)} for l in LABELS}
  result=statistics(sc,pp)
  for group in result['comparisons'].values():
   for r in group.values():self.assertEqual(r['delta'],0);self.assertEqual(r['ci95'],[0,0])
if __name__=='__main__':unittest.main()
