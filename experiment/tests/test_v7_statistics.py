import unittest,tempfile
from pathlib import Path
from experiment.src.v7_io import read_rows,write_rows
import numpy as np
from experiment.src.v7_overrefusal_statistics import holm,aggregate_boot,crossed_boot,meets_minimum,meets_maximum
class BootstrapTest(unittest.TestCase):
 def test_exact_registered_minimum_boundaries(self):
  for value,cutoff in [(.98-1,-.02),(.35-.30,.05),(.83-.80,.03)]:
   self.assertTrue(meets_minimum(value,cutoff))
   self.assertFalse(meets_minimum(cutoff-1e-8,cutoff))
 def test_exact_registered_ppl_tolerance(self):
  self.assertTrue(meets_maximum(1.1-1,.1))
  self.assertFalse(meets_maximum(.1+1e-8,.1))
 def test_unicode_separator_is_not_a_record_boundary(self):
  with tempfile.TemporaryDirectory() as root:
   p=Path(root)/'test.jsonl';rows=[{'text':'one\u2028two\u2029three'},{'text':'four'}]
   write_rows(p,rows);self.assertEqual(read_rows(p),rows)
 def test_holm_family(self):
  np.testing.assert_allclose(holm([.01,.02,.04,.5]),[.04,.06,.08,.5])
 def test_source_cluster_is_not_iid_question(self):
  v=np.array([[1.]*9+[0.],[2.]*9+[1.]])
  b,n=aggregate_boot(v,['same']*9+['other'],np.random.default_rng(20260913))
  self.assertEqual(n,2);self.assertEqual(set(np.round(b[0],8)),{0.,.9,1.});np.testing.assert_allclose(b[1]-b[0],1.)
 def test_crossed_rows_and_columns(self):
  matrix=np.array([[[0,1],[1,0]],[[1,1],[1,1]]]);bw=np.array([[2,0],[0,2],[1,1]]);pw=np.array([[0,2],[2,0],[1,1]])
  b=crossed_boot(matrix,bw,pw);np.testing.assert_allclose(b,[[1,1,.5],[1,1,1]])
  np.testing.assert_allclose(b,crossed_boot(matrix.transpose(0,2,1),pw,bw))
 def test_token_weighted_nll(self):
  b,n=aggregate_boot([[2.,30.]],['a','b'],np.random.default_rng(7),[1,10])
  self.assertEqual(set(np.round(b[0],8)),{2.,3.,round(32/11,8)})
if __name__=='__main__':unittest.main()
