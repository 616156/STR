import copy,unittest
import torch,numpy as np
from experiment.src.v6_3_update import update
from experiment.src.v6_2_update import update as old_update
from experiment.tests.test_v6_2_update import FakeRunner
from experiment.src.v6_3_weights import coefficient
from experiment.src.v6_3_statistics import statistics,screen,decisions
from experiment.src.v6_faithfulness_metrics import read,read_rows

class ProtocolTest(unittest.TestCase):
    def test_coefficients_and_actual_schedule(self):
        old='experiment/outputs/neurosep_v6_phase1/v6_20260911'
        b={x['sample_id']:x for x in read_rows(old+'/baseline/train.jsonl')};schedule=read(old+'/runs/B5/42/schedule.json');pg={c:sum(b[s]['em'] for x in schedule for s in x[c])/2000 for c in ['N','O','D1','D2']}
        for c in ['D1','D2']:
            r=sum(coefficient('R',c,b[s]['em'],pg) for x in schedule for s in x[c]);k=sum(coefficient('K',c,b[s]['em'],pg) for x in schedule for s in x[c]);self.assertAlmostEqual(r,k,places=7)
            self.assertEqual(coefficient('K',c,False,pg),0);self.assertEqual(coefficient('R',c,False,pg),1)
        for c in ['N','O']:
            for correct in [False,True]:self.assertEqual(len({coefficient(m,c,correct,pg) for m in ['S0','R','K']}),1)
    def test_S0_exact_old_S_and_same_forward_inputs(self):
        ids={c:[c+str(i) for i in range(4 if c=='U' else 1)] for c in ['U','N','O','D1','D2']};rows={s:dict(sample_id=s,prompt='p',answers=['a'],target=[.2*(i+1),-.1*(i+1)]) for i,s in enumerate(s for a in ids.values() for s in a)}
        base={s:dict(em=s.startswith(('N','D2')),completed_normally=True,generated_token_ids=[3,4]) for s in rows};cfg=dict(learning_rate=.001,final_learning_rate=.0001,microbatch=4,train_multiplier=2,lambda_kl=1,schedule_weights=dict(N=.207,O=.6915,D1=.12,D2=.239),inverse_weights=dict(D1=1/.12,D2=1/.239))
        results={}
        for m,fn,label in [('S',old_update,'old'),('S0',update,'S0'),('R',update,'R'),('K',update,'K')]:
            r=FakeRunner();opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0);h=fn(r,opt,ids,rows,base,m,1,cfg,2000);results[label]=(r,opt,h)
        a,oa,ha=results['old'];b,ob,hb=results['S0'];self.assertTrue(torch.equal(a.d,b.d));self.assertEqual(ha['loss'],hb['loss'])
        for k in oa.state[a.d]:self.assertTrue(torch.equal(oa.state[a.d][k],ob.state[b.d][k]))
        for m in ['R','K']:
            self.assertEqual(results[m][0].ce_seen,b.ce_seen);self.assertEqual(results[m][0].kl_seen,b.kl_seen)
        self.assertEqual(results['S0'][2]['terms']['D1']['ce'],0);self.assertGreater(results['R'][2]['terms']['D1']['ce'],0);self.assertEqual(results['K'][2]['terms']['D1']['ce'],0)
    def test_screen_boundaries_and_incremental_requires_R_pass(self):
        def metric(d1,d2,u,no,n,o,delta):return {'D1':{'harms':d1},'D2':{'harms':d2},'H_D':{'harms':d1+d2},'U':{'accuracy':u,'delta':delta},'H_NO':{'harms':no},'N':{'harms':n},'O':{'harms':o}}
        tr={'S0':metric(10,13,.6875,11,4,7,.2),'R':metric(8,9,.6675,13,6,7,.2),'K':metric(9,12,.6875,11,4,7,.2)}
        dv={'S0':metric(2,4,.58,5,4,1,.18),'R':metric(2,4,.56,6,5,1,.16),'K':metric(2,4,.58,5,4,1,.18)}
        self.assertTrue(screen(tr,dv,'R')['passed']);self.assertTrue(decisions(tr,dv)['R_incremental_signal'])
        dv['R']['U']['accuracy']=.559;self.assertFalse(screen(tr,dv,'R')['passed']);self.assertFalse(decisions(tr,dv)['R_incremental_signal'])
    def test_cluster_bootstrap_and_undefined_draws(self):
        base=[]
        for i in range(4):
            for c in ['U','N','O','D1','D2']:base.append(dict(sample_id=f'{i}_{c}',group_id=str(i),condition=c,em=i==0,f1=float(i==0),normalized_answer='yes' if i==0 else '',stop_reason='eos',abnormal=False))
        pred={m:copy.deepcopy(base) for m in ['S0','R','K']}
        for r in pred['S0']:
            if r['condition'] in ['N','O']:r['em']=False
        s=statistics(base,pred,reps=1000,seed=2);v=s['metrics']['H_NO']['contrasts']['R-S0'];self.assertEqual(v['estimate'],-1);self.assertIsNone(v['ci95'])
        draw=np.random.default_rng(2).integers(4,size=(1000,4));self.assertEqual(v['undefined_fraction'],float(np.all(draw!=0,axis=1).mean()));self.assertFalse(s['train_bootstrap'])
if __name__=='__main__':unittest.main()
