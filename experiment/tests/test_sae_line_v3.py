import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from experiment.src.sae_line_v3_metrics import plateau,select_feasible,evaluate_rows
from experiment.src.trainable_sae_subset import LearnableDirection
from experiment.src.run_sae_line_v3 import save

class V3Tests(unittest.TestCase):
    def test_fixed_denominator_keeps_lost_answers_and_transition_counts(self):
        def row(i,a,g):return {'sample_id':str(i),'parsed_answer':a,'gold_answer':g,'correct':int(a==g),'format_valid':1,'joint':int(a==g),'degradation_reasons':[],'answer_text':str(a)}
        base=[row(0,'A','A'),row(1,'B','C'),row(2,'A','D')];new=[row(0,None,'A'),row(1,'C','C'),row(2,'B','D')]
        m=evaluate_rows(base,new,repeats=20)
        self.assertEqual(m['F_denominator'],3);self.assertEqual(m['F'],1.)
        self.assertEqual(m['exclusive_transition_counts']['answer_lost'],1)
        self.assertEqual(sum(m['exclusive_transition_counts'].values()),3)
    def test_plateau_is_not_inferred_from_one_checkpoint_and_tracks_rotation(self):
        cfg={'steps':[1000,1500,2000],'max_error_count_range':1,'max_adjacent_answer_loss_improvement':.01,'high_train_F_threshold':.05}
        es=[{'step':s,'teacher':{'losses':{'answer':loss}},'train':{'answer_errors':8,'F':8/128,'transitions':[{'sample_id':str(i),'changed':i in ids} for i in range(16)]}} for s,loss,ids in [(1000,.5,set(range(8))),(1500,.498,set(range(4,12))),(2000,.497,set(range(8,16)))]]
        p=plateau(es,cfg);self.assertTrue(p['plateau']);self.assertEqual(p['persistent_error_ids'],[]);self.assertEqual(len(p['rotating_error_ids']),16)
        es[-1]['teacher']['losses']['answer']=.4;self.assertFalse(plateau(es,cfg)['plateau'])
    def test_selection_never_substitutes_high_format_failure(self):
        a={'arm':'A1','step':500,'kind':'sae','behavior_pass':False,'fidelity_pass':True,'dev':{'J':1.,'F':.1}}
        self.assertIsNone(select_feasible([a]));b=copy.deepcopy(a);b.update(arm='A2',behavior_pass=True,fidelity_pass=False);self.assertIsNone(select_feasible([a,b]))
        b['kind']='direction';self.assertEqual(select_feasible([a,b]),b)
    def test_adam_checkpoint_resume_preserves_next_update(self):
        class Base:W_dec=torch.tensor([[1.,0.,0.]])
        a=LearnableDirection(Base(),0);opt=torch.optim.AdamW(a.parameters(),lr=.001,weight_decay=0)
        def step(model,optimizer):
            optimizer.zero_grad();(model.direction-torch.tensor([0.,1.,.5])).square().sum().backward();optimizer.step();model.project()
        for _ in range(3):step(a,opt)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'resume.pt';save(path,{'control':a.trainable_state(),'optimizer':opt.state_dict()});state=torch.load(path,weights_only=True)
            b=LearnableDirection(Base(),0);b.load_trainable_state(state['control']);other=torch.optim.AdamW(b.parameters(),lr=.001,weight_decay=0);other.load_state_dict(state['optimizer']);step(a,opt);step(b,other)
            self.assertTrue(torch.equal(a.direction,b.direction))
    def test_same_continuation_exposure_schedule_for_three_arms(self):
        rng=np.random.default_rng(2026090802);all_batches=np.array([rng.choice(128,8,replace=False) for _ in range(2000)])
        resumed=np.random.default_rng(2026090802)
        for _ in range(500):resumed.choice(128,8,replace=False)
        continuation=np.array([resumed.choice(128,8,replace=False) for _ in range(1500)])
        np.testing.assert_array_equal(all_batches[500:],continuation);self.assertEqual(np.bincount(continuation.ravel(),minlength=128).sum(),12000)
if __name__=='__main__':unittest.main()
