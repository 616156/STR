"""Meaningful preflight tests for temporal intervention and loss isolation."""
import unittest,torch
from types import SimpleNamespace
from experiment.src.v8_experiment import objective
from experiment.src.v8_model import V8Runner

class FakeRunner:
 def __init__(self):self.d=torch.tensor(1.,requires_grad=True);self.calls=[]
 def ce(self,rr,a):self.calls.append(('ce',[r['condition'] for r in rr],[r['answers'][0] for r in rr]));return self.d*torch.ones(len(rr))
 def kl(self,rr,b,a):self.calls.append(('kl',[r['condition'] for r in rr],None));return self.d*torch.ones(len(rr))

class V8Test(unittest.TestCase):
 def batch(self):return [dict(condition=g,sample_id=f'{g}{i}',natural_answer='natural',edited_answer='edited',q=1) for g,n in [('R',4),('K',4),('G',2),('H',2)] for i in range(n)]
 def test_loss_isolation(self):
  expected={'A':3.,'B':2.,'C':3.,'D':3.5,'E':3.5}
  for m,total in expected.items():
   r=FakeRunner();out=objective(r,self.batch(),{},1,m);self.assertAlmostEqual(out['loss'],total);self.assertAlmostEqual(float(r.d.grad),total)
   self.assertEqual(out['K_KL'],.5 if m in ['D','E'] else 0)
   self.assertEqual(out['K_CE'],.5 if m=='A' else 0)
   ce=[c for c in r.calls if c[0]=='ce'];self.assertTrue(all(all(x==('edited' if m=='A' else 'natural') for x in c[2]) for c in ce))
 def test_q_zero_keeps_ce_and_group_denominator(self):
  rr=self.batch();rr[-1]['q']=0;r=FakeRunner();v=objective(r,rr,{},1,'D');self.assertAlmostEqual(v['H_CE'],.5);self.assertAlmostEqual(v['H_KL'],.25)
 def test_window_teacher_and_decode_masks(self):
  for w in [0,1,8,32]:
   r=V8Runner.__new__(V8Runner);r.module=torch.nn.Identity();r.d=torch.nn.Parameter(torch.ones(3));r.beta=1.;r.window=w
   mask=torch.tensor([[False,True,True,True],[False,False,True,True]])
   h=torch.zeros(2,4,3)
   with r.intervene(1,mask=mask,audit=True) as e:y=r.module(h)
   self.assertEqual([sum(row) for row in e[0]['mask']],[min(w,3) if w else 3,min(w,2) if w else 2])
   with r.intervene(1,active_state={'active':torch.tensor([True,False])},audit=True) as e:
    r.module(h)
    for _ in range(35):r.module(torch.zeros(2,1,3))
   self.assertTrue(all(not any(row[1]) for row in [x['mask'] for x in e]))
   if w:self.assertTrue(all(not any(any(row) for row in x['mask']) for x in e[w:]))
if __name__=='__main__':unittest.main()
