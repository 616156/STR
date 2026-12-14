"""Regression checks for exact Full arithmetic and zero-weight sample presentation."""
import copy,unittest
import torch
from experiment.src.v6_2_update import update
from experiment.src.v6_1_update import update as previous_update

class FakeRunner:
    def __init__(self):
        self.d=torch.nn.Parameter(torch.tensor([.6,.8]));self.model=torch.nn.Linear(2,2);self.model.requires_grad_(False);self.ce_seen=[];self.kl_seen=[]
    def ce(self,rows,multiplier=1.):
        self.ce_seen.extend(x['sample_id'] for x in rows)
        return torch.stack([((multiplier*self.d-torch.tensor(x['target']))**2).sum() for x in rows])
    def kl(self,rows,baseline,multiplier=1.):
        self.kl_seen.extend(x['sample_id'] for x in rows)
        return torch.stack([(multiplier*self.d[0]+.3*self.d[1])**2 for x in rows])
    def encode(self,prompt):return [1,2]
    def target(self,answer):return [3,4]

class UpdateTest(unittest.TestCase):
    def setup_data(self):
        ids={c:[c+str(i) for i in range(4 if c=='U' else 1)] for c in ['U','N','O','D1','D2']}
        rows={sid:dict(sample_id=sid,prompt='p',answers=['a'],target=[.2*(i+1),-.1*(i+1)]) for i,sid in enumerate(sid for a in ids.values() for sid in a)}
        base={sid:dict(em=sid.startswith(('N','D2')),completed_normally=True,generated_token_ids=[3,4]) for sid in rows}
        cfg=dict(learning_rate=.001,final_learning_rate=.0001,microbatch=4,train_multiplier=2,lambda_kl=1,schedule_weights=dict(N=.207,O=.6915,D1=.12,D2=.239))
        return ids,rows,base,cfg
    def run_update(self,fn,method):
        r=FakeRunner();opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0);batch,rows,base,cfg=self.setup_data();h=fn(r,opt,batch,rows,base,method,1,cfg,2000);return r,opt,h
    def test_full_exactly_preserves_previous_update(self):
        a,oa,ha=self.run_update(previous_update,'D');b,ob,hb=self.run_update(update,'F')
        self.assertTrue(torch.equal(a.d,b.d));self.assertEqual(ha['loss'],hb['loss'])
        for k in oa.state[a.d]:self.assertTrue(torch.equal(oa.state[a.d][k],ob.state[b.d][k]))
    def test_selective_zero_ce_still_forward_and_same_kl(self):
        a,_,ha=self.run_update(update,'F');s,_,hs=self.run_update(update,'S');w,_,hw=self.run_update(update,'W')
        self.assertEqual(a.ce_seen,s.ce_seen);self.assertEqual(a.ce_seen,w.ce_seen)
        self.assertEqual(a.kl_seen,s.kl_seen);self.assertEqual(a.kl_seen,w.kl_seen)
        for c in ['O','D1']:self.assertEqual(hs['terms'][c]['ce'],0);self.assertEqual(hs['terms'][c]['presented'],1)
        self.assertEqual(hs['terms']['U']['ce'],ha['terms']['U']['ce'])
        self.assertAlmostEqual(hw['terms']['N']['ce_coefficient_sum'],.207,places=6)
if __name__=='__main__':unittest.main()
