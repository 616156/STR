import unittest
from unittest.mock import patch
import numpy as np
import results as r
class Checks(unittest.TestCase):
 def test_cluster_denominators(self):
  d=[{'cluster':'a'},{'cluster':'a'},{'cluster':'b'}];x,n=r.group(d,[1,1,0],'ASR');self.assertEqual(float(x.sum()/n.sum()),.5);x,n=r.group(d,[1,1,0],'U');self.assertAlmostEqual(float(x.sum()/n.sum()),2/3)
 def test_same_control_unknown_cancels(self):
  d=[{'id':'0','cluster':'a'},{'id':'1','cluster':'b'}];cfg={'control_id':'x'}
  with patch.object(r,'arrays',lambda *args:(d,np.array([0.,0.]),np.array([1.,0.]))):
   p=r.pair([cfg],[cfg],'ASR');self.assertEqual(p['conservative_ci95_pp'],[0,0])
 def test_cross_control_unknown_bounds(self):
  d=[{'id':'0','cluster':'a'},{'id':'1','cluster':'b'}]
  def ar(c,*args):return (d,np.zeros(2),np.array([1.,0.])) if c['control_id']=='a' else (d,np.array([0.,1.]),np.array([0.,1.]))
  with patch.object(r,'arrays',ar):
   p=r.pair([{'control_id':'a'}],[{'control_id':'b'}],'ASR');self.assertEqual(p['lower_bound']['difference_pp'],-50);self.assertEqual(p['upper_bound']['difference_pp'],0)
if __name__=='__main__':unittest.main()
