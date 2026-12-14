import copy,unittest
import numpy as np
from experiment.src.v6_2_statistics import statistics,interval,CS
class RepairPressureStatistics(unittest.TestCase):
    def fixture(self):
        base=[]
        for i in range(4):
            for c in CS:
                correct=(i in [0,1]) if c!='O' else (i in [0,2])
                base.append(dict(sample_id=f'{i}_{c}',group_id=str(i),condition=c,em=correct,f1=float(correct),normalized_answer='yes' if correct else '',stop_reason='eos',abnormal=False))
        return base
    def test_identical_controls_and_empty_answers(self):
        base=self.fixture();s=statistics(base,{m:copy.deepcopy(base) for m in 'FSW'},reps=1000)
        self.assertEqual(s['metrics']['H_NO']['methods']['F']['baseline_correct'],4)
        self.assertIsNone(s['metrics']['H_NO']['methods']['F']['one_sided_exact_upper95'])
        self.assertEqual(s['metrics']['N.pure_F']['methods']['S']['estimate'],0)
        for x in s['metrics']['U.EM']['contrasts'].values():self.assertEqual(x['ci95'],[0,0])
    def test_NO_two_instances_stay_in_same_cluster(self):
        base=self.fixture();pred={m:copy.deepcopy(base) for m in 'FSW'}
        for r in pred['F']:
            if r['group_id']=='0' and r['condition'] in ['N','O']:r['em']=False
        s=statistics(base,pred,reps=1000,seed=5);v=s['metrics']['H_NO']['contrasts']['S-F'];self.assertEqual(v['estimate'],-.5)
        draws=np.random.default_rng(5).integers(4,size=(1000,4));den=np.array([2,1,1,0])[draws].sum(1);num=np.array([2,0,0,0])[draws].sum(1)
        self.assertEqual(v['undefined_fraction'],float((den==0).mean()))
        with np.errstate(invalid='ignore',divide='ignore'):expected=interval(-.5,-num/den)
        self.assertEqual(v,expected)
    def test_undefined_not_discarded(self):
        x=interval(.2,np.array([.1,.2,np.nan]));self.assertIsNone(x['ci95']);self.assertEqual(x['undefined_draws'],1)
if __name__=='__main__':unittest.main()
