import unittest
import numpy as np
import torch
from experiment.src.v4_data_scale_utils import learning_rate,schedule,proportional_order,metrics,candidate,budget,paired_differences
from experiment.src.behavior_objective_v2 import separated_terms

class V4Tests(unittest.TestCase):
    def test_lr_and_no_reset_boundary(self):
        self.assertEqual(learning_rate(500),.01);self.assertAlmostEqual(learning_rate(501),.001);self.assertAlmostEqual(learning_rate(4000),.0001)
        self.assertTrue(all(learning_rate(t+1)<=learning_rate(t) for t in range(501,4000)))
    def test_epoch_schedule_and_exposure(self):
        for n in [128,512,1024]:
            a=schedule(n);self.assertEqual(a.shape,(4000,8));self.assertTrue(np.array_equal(a,schedule(n)))
            flat=a.ravel()
            for i in range(0,len(flat)-n+1,n):self.assertEqual(len(set(flat[i:i+n])),n)
            c=np.bincount(flat,minlength=n);self.assertEqual(c.sum(),32000);self.assertLessEqual(c.max()-c.min(),1)
    def test_proportional_prefix_without_gold(self):
        rows=[dict(id=i,subject='a' if i<80 else 'b',gold='A') for i in range(100)]
        a=proportional_order(rows,lambda r:(r['subject'],),42)
        b=proportional_order([dict(r,gold='D') for r in rows],lambda r:(r['subject'],),42)
        self.assertEqual([r['id'] for r in a],[r['id'] for r in b]);self.assertEqual(sum(r['subject']=='a' for r in a[:20]),16)
        self.assertEqual(len(set(r['id'] for r in a)),100)
    def test_fixed_F_denominator_with_missing_baseline(self):
        def row(i,a,g):return dict(sample_id=str(i),parsed_answer=a,gold_answer=g,correct=int(a==g),format_valid=0,joint=0,degradation_reasons=[],completed_normally=True,answer_text=str(a))
        base=[row(0,'A','A'),row(1,None,'B'),row(2,'C','D')];new=[row(0,None,'A'),row(1,'B','B'),row(2,'D','D')]
        m=metrics(base,new);self.assertEqual(m['F_denominator'],2);self.assertEqual(m['answer_changes'],2);self.assertEqual(m['F'],1);self.assertEqual(m['A'],2/3);self.assertEqual(m['transition_counts']['baseline_unextractable'],1)
        d=paired_differences(metrics(base,base),m);self.assertEqual(d['F']['difference_larger_minus_smaller'],1)
    def test_selection_ties_and_budget_are_distinct(self):
        def e(s,j,f):return dict(step=s,dev=dict(J=j,F=f,delta_J=j,delta_A=0))
        vals=[e(500,.89,.01),e(1000,.95,.1),e(1500,.96,.1),e(2000,.96,.1)]
        c=candidate(vals);self.assertEqual(c['step'],1500);self.assertFalse(budget(c['dev']));self.assertIsNone(candidate([vals[0]]))
    def test_three_losses_do_not_depend_on_unused_reference(self):
        torch.manual_seed(42);logits=torch.randn(2,6,12,requires_grad=True);y=[[1,2,3,7,4,5],[1,2,3,8,4,5]];mask=[[1,1,1,0,1,1]]*2
        a,_=separated_terms(logits,y,mask,[6,7,8,9],[[-1.386]*4]*2);b,_=separated_terms(logits,y,mask,[6,7,8,9],[[-.1,-5,-4,-3]]*2)
        for k in ['start','wrap','answer']:self.assertTrue(torch.equal(a[k],b[k]))
        expected=torch.nn.functional.cross_entropy(logits[:,3],torch.tensor([7,8]));self.assertTrue(torch.equal(a['answer'],expected))

if __name__=='__main__':unittest.main()
