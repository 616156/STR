"""Tests for paired interaction, pure change rate, and undefined bootstrap denominators."""
import copy
import unittest
import numpy as np
from experiment.src.v6_1_statistics import statistics,interval,CS

class StrengthStatisticsTest(unittest.TestCase):
    def fixture(self):
        base=[]
        for i in range(4):
            for c in CS:base.append(dict(sample_id=f'{i}_{c}',group_id=str(i),condition=c,em=i<2,f1=float(i<2),normalized_answer='yes' if i<2 else '',stop_reason='eos',abnormal=False))
        return base
    def test_identical_methods_zero_contrasts_and_empty_not_change(self):
        b=self.fixture();s=statistics(b,{m:copy.deepcopy(b) for m in 'ABCD'},reps=1000,seed=2)
        for c in CS:
            self.assertEqual(s['metrics'][c+'.pure_F']['methods']['A']['estimate'],0)
            for x in s['metrics'][c+'.EM']['contrasts'].values():self.assertEqual(x['ci95'],[0,0])
        h=s['metrics']['H_macro']['contrasts']['interaction'];self.assertEqual(h['estimate'],0);self.assertIsNone(h['ci95']);self.assertGreater(h['undefined_fraction'],0)
    def test_known_kl_interaction(self):
        b=self.fixture();pred={m:copy.deepcopy(b) for m in 'ABCD'}
        for m in ['B','C','D']:
            for x in pred[m]:
                if x['group_id']=='0':x['em']=False;x['normalized_answer']='changed';x['f1']=0
        s=statistics(b,pred,reps=1000,seed=5)
        h=s['metrics']['H_macro']['contrasts'];self.assertEqual(h['B-A (K1)']['estimate'],.5);self.assertEqual(h['D-C (K2)']['estimate'],0);self.assertEqual(h['interaction']['estimate'],-.5)
        self.assertEqual(s['metrics']['U.EM']['contrasts']['interaction']['estimate'],.25)
        self.assertEqual(s['metrics']['N.H']['methods']['B']['baseline_correct'],2)
        self.assertEqual(s['metrics']['N.H']['methods']['B']['harms'],1)
    def test_undefined_draw_not_silently_dropped(self):
        x=interval(.1,np.array([0.,.2,np.nan]));self.assertIsNone(x['ci95']);self.assertEqual(x['undefined_draws'],1);self.assertEqual(x['undefined_fraction'],1/3)
if __name__=='__main__':unittest.main()
