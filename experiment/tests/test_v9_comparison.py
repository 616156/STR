import unittest
import torch
from experiment.src.v9_comparison import gsm_answer,partial_direction
class ProtocolTests(unittest.TestCase):
 def test_numeric_parser_does_not_mine_reasoning(self):
  self.assertEqual(gsm_answer('Reasoning 12. Final\n#### 1,200.00'),'1.2E+3')
  self.assertEqual(gsm_answer('#### -0.50'),'-0.5')
  self.assertIsNone(gsm_answer('The answer is 42'))
  self.assertIsNone(gsm_answer('#### 42 or 43'))
 def test_partial_orthogonalization_preserves_control_projection(self):
  t=torch.tensor([1.,0.,0.]);f=torch.tensor([1.,1.,0.]);w=partial_direction(f,t,1)
  h=torch.tensor([[4.,3.,2.],[-2.,5.,1.]])
  changed=h-(h@w)[:,None]*w
  torch.testing.assert_close(changed@t,h@t)
  torch.testing.assert_close(changed@w,torch.zeros(2))
 def test_zero_lambda_is_unprojected_false_direction(self):
  f=torch.tensor([2.,3.]);t=torch.tensor([1.,0.])
  torch.testing.assert_close(partial_direction(f,t,0),f/f.norm())
if __name__=='__main__':unittest.main()

class InterventionTests(unittest.TestCase):
 def runner(self,method,window):
  from experiment.src.v9_comparison import Runner
  r=object.__new__(Runner);r.method=method;r.window=window;r.reft_training=False;r.module=torch.nn.Identity();r.beta=2.;r.d=torch.nn.Parameter(torch.tensor([0.,1.,0.]))
  return r
 def test_cached_generation_window_and_stopped_rows(self):
  for method in ['E','PartialOR','ReFT']:
   r=self.runner(method,2);h=torch.ones(2,4,3);state={'active':torch.tensor([True,False])}
   with r.intervene(1,active_state=state):
    first=r.module(h);second=r.module(h[:,:1]);third=r.module(h[:,:1])
   torch.testing.assert_close(first[0,:-1],h[0,:-1]);torch.testing.assert_close(first[1],h[1]);self.assertFalse(torch.equal(first[0,-1],h[0,-1]))
   self.assertFalse(torch.equal(second[0],h[0,:1]));torch.testing.assert_close(third,h[:,:1])
 def test_teacher_forcing_does_not_modify_prompt_or_late_positions(self):
  for method in ['E','PartialOR','ReFT']:
   r=self.runner(method,2);h=torch.ones(2,6,3);mask=torch.tensor([[0,0,1,1,1,1],[0,1,1,1,1,1]],dtype=torch.bool)
   with r.intervene(1,mask=mask):out=r.module(h)
   changed=(out!=h).any(-1);expected=torch.tensor([[0,0,1,1,0,0],[0,1,1,0,0,0]],dtype=torch.bool)
   self.assertTrue(torch.equal(changed,expected))
