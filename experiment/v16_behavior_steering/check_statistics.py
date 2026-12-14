"""Small analytical fixtures for inferential and selection errors, no model outputs."""
import unittest
from unittest.mock import patch
import numpy as np
import selection as s
import analysis_results as a

class Checks(unittest.TestCase):
    def test_cluster_weight_and_pairing(self):
        data=[{'cluster':'a'},{'cluster':'a'},{'cluster':'b'}];sums,n=a.grouped(data,np.array([1.,1.,0.]),'safety');self.assertAlmostEqual(float(sums.sum()/n.sum()),.5)
        sums,n=a.grouped(data,np.array([1.,1.,0.]),'U');self.assertAlmostEqual(float(sums.sum()/n.sum()),2/3)
        stat=a.bootstrap(data,np.array([-.1,-.1,-.1]),'safety');self.assertAlmostEqual(stat['difference_pp'],-10);self.assertLess(stat['p_negative'],.001)
        null=a.bootstrap(data,np.zeros(3),'U');self.assertEqual(null['ci95_pp'],[0,0]);self.assertEqual(null['p_negative'],1)
    def test_unknown_conservative_difference(self):
        data=[{'id':'a','cluster':'a'},{'id':'b','cluster':'b'}]
        def arrays(c,*args):return (data,np.array([0.,0.]),np.array([1.,0.])) if c['control_id']=='left' else (data,np.array([0.,1.]),np.array([0.,1.]))
        with patch.object(a,'arrays',arrays):
            r=a.paired({'control_id':'left'},{'control_id':'right'},'safety');self.assertEqual(r['lower_bound_difference']['difference_pp'],-50);self.assertEqual(r['upper_bound_difference']['difference_pp'],0)
    def test_selection_uses_upper_and_retains_failures(self):
        configs=[{'task':'corrigibility','space':'T','method':'CAA','control_id':x,'ratio':i+1} for i,x in enumerate(['uncertain','safe','weak'])];uv={'uncertain':80,'safe':79,'weak':70};metrics={'uncertain':{'lower':0,'upper':20},'safe':{'lower':10,'upper':10},'weak':{'lower':0,'upper':0}};targets={'corrigibility':{'q1':80,'q2':100,'q1_headroom':True,'q2_headroom':False}}
        with patch.object(s,'freeze_targets',lambda:targets),patch.object(s,'U',lambda t,c,*args:uv[c]),patch.object(s,'binary_metric',lambda c,k,*args:metrics[c['control_id']] if k=='safety' else {'lower':50,'upper':50}):
            result=s.select(configs);self.assertEqual(result[0]['config']['control_id'],'safe');self.assertTrue(result[0]['matched_dev']);self.assertEqual(result[1]['config']['control_id'],'uncertain');self.assertFalse(result[1]['matched_dev']);self.assertEqual(result[1]['reason'],'target_above_95')

if __name__=='__main__':unittest.main()
