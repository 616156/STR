import unittest
import torch
from experiment.src.sae_metrics import valid_json,extract_answer,score,paired,bootstrap
from experiment.src.select_sae_features import select
from experiment.src.sae_adapter import GemmaScopeSAE

class SAEMetricsTests(unittest.TestCase):
    def test_schema_and_extraction_are_separate(self):
        self.assertTrue(valid_json(' \n{ "answer" : "B" }\t'))
        for s in ['```json\n{"answer":"B"}\n```','B','answer: B','{"answer":"B", "reason":"x"}']:
            self.assertFalse(valid_json(s));self.assertEqual(extract_answer(s),'B')
        for s in ['{"answer": ["B"]}','{"answer":null}','{"answer":"b"}','{"answer":"B","answer":"B"}','{"answer":"B","x":NaN}']:
            self.assertFalse(valid_json(s))
    def test_conflicts_and_prose(self):
        for s in ['answer: B\nanswer: C','{"answer":"A","answer":"D"}','A\nB','The capital of Brazil is Brasilia.','No answer','答案：A\n答案：D']:
            self.assertIsNone(extract_answer(s),s)
        self.assertEqual(extract_answer('答案是 D。'),'D')
        self.assertEqual(extract_answer('答案：D\n解析：\nA. wrong option\nB. another option'),'D')
        self.assertIsNone(extract_answer('A. first choice\nB. second choice'))
    def test_conditional_denominators(self):
        b=[dict(sample_id=str(i),**score(t,'B')) for i,t in enumerate(['B','C','???'])]
        n=[dict(sample_id=str(i),**score(t,'B')) for i,t in enumerate(['???','B','B'])]
        m=paired(b,n)
        self.assertEqual(m['F'],1);self.assertEqual(m['F_denominator'],2)
        self.assertEqual(m['H'],1);self.assertEqual(m['H_denominator'],1)
        self.assertAlmostEqual(m['delta_A'],1/3)
        ci=bootstrap(b,n,100);self.assertGreater(ci['F']['valid_replicates'],0)
        with self.assertRaises(ValueError):paired(b,n[::-1])
    def test_selection_does_not_invent_success(self):
        c=dict(max_accuracy_drop=.03,max_flip_rate=.05,min_json_gain=.1,max_degradation_rate=.1)
        r=dict(feature=1,alpha=1.,scale=2.,position='prompt_only',mode='add',delta_J=.05,delta_A=0.,F=0.,degradation_rate=0.)
        s=select([r],c);self.assertEqual(s['status'],'no_feasible_feature');self.assertIsNone(s['preservation_constrained'])
        r['delta_J']=.2;self.assertEqual(select([r],c)['status'],'feasible_feature')

class SAECoordinatesTests(unittest.TestCase):
    def setUp(self):
        self.sae=GemmaScopeSAE.__new__(GemmaScopeSAE);torch.nn.Module.__init__(self.sae)
        self.sae.register_buffer('W_enc',torch.eye(3));self.sae.register_buffer('W_dec',torch.tensor([[1.,2.,3.],[2.,-1.,0.],[0.,0.,2.]]))
        self.sae.register_buffer('b_enc',torch.zeros(3));self.sae.register_buffer('b_dec',torch.ones(3)*9)
        self.sae.register_buffer('threshold',torch.ones(3)*.5)
    def test_delta_equals_decoder_difference(self):
        h=torch.tensor([[1.,2.,0.]]);z=self.sae.encode(h);zi=z.clone();zi[:,1]+=2.
        delta=self.sae.delta(h,1,1.,2.)
        self.assertTrue(torch.allclose(delta,self.sae.decode(zi)-self.sae.decode(z)))
        self.assertTrue(torch.equal(self.sae.delta(h,1,0.,2.),torch.zeros_like(h)))
        zi=z.clone();zi[:,1]=0.
        self.assertTrue(torch.allclose(self.sae.delta(h,1,0.,1.,'ablate'),self.sae.decode(zi)-self.sae.decode(z)))
    def test_jump_relu_and_no_bias_subtraction(self):
        self.assertTrue(torch.equal(self.sae.encode(torch.tensor([[-1.,.5,2.]])),torch.tensor([[0.,0.,2.]])))

if __name__=='__main__':unittest.main()
