import copy,unittest
import torch,numpy as np
from experiment.src.v6_4_update import update
from experiment.src.v6_3_update import update as old_update
from experiment.tests.test_v6_2_update import FakeRunner
from experiment.src.v6_4_weights import coefficient,METHODS,ETAS
from experiment.src.v6_4_statistics import statistics,screen,decisions
from experiment.src.v6_faithfulness_metrics import read,read_rows

class ProtocolTest(unittest.TestCase):
    def test_coefficients_and_actual_schedule(self):
        old='experiment/outputs/neurosep_v6_phase1/v6_20260911'
        b={x['sample_id']:x for x in read_rows(old+'/baseline/train.jsonl')};schedule=read(old+'/runs/B5/42/schedule.json')
        for m,eta in ETAS.items():
            total=0
            for c in ['U','N','O','D1','D2']:
                value=sum(coefficient(m,c,b[s]['em']) for x in schedule for s in x[c]);total+=value
                if c in ['D1','D2']:
                    correct=240 if c=='D1' else 478
                    self.assertEqual(value,correct+(2000-correct)*eta)
                    self.assertEqual(coefficient(m,c,False),eta);self.assertEqual(coefficient(m,c,True),1)
            self.assertEqual(total,dict(E0=10515,E025=11335.5,E05=12156,E1=13797)[m])
    def test_endpoints_exact_and_same_forward_inputs(self):
        ids={c:[c+str(i) for i in range(4 if c=='U' else 1)] for c in ['U','N','O','D1','D2']}
        rows={s:dict(sample_id=s,prompt='p',answers=['a'],target=[.2*(i+1),-.1*(i+1)]) for i,s in enumerate(s for a in ids.values() for s in a)}
        base={s:dict(em=s.startswith(('N','D2')),completed_normally=True,generated_token_ids=[3,4]) for s in rows}
        cfg=dict(learning_rate=.001,final_learning_rate=.0001,microbatch=4,train_multiplier=2,lambda_kl=1,conditions={m:dict(d_repair_weight=e) for m,e in ETAS.items()})
        results={}
        for m,fn in [('S0',old_update),('R',old_update)]+[(m,update) for m in METHODS]:
            r=FakeRunner();opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0);h=fn(r,opt,ids,rows,base,m,1,cfg,2000);results[m]=(r,opt,h)
        for old,new in [('S0','E0'),('R','E1')]:
            a,oa,ha=results[old];b,ob,hb=results[new];self.assertTrue(torch.equal(a.d,b.d))
            for key in ha:
                if key!='seconds':self.assertEqual(ha[key],hb[key])
            for key in oa.state[a.d]:self.assertTrue(torch.equal(oa.state[a.d][key],ob.state[b.d][key]))
        for m in METHODS:
            self.assertEqual(results[m][0].ce_seen,results['E0'][0].ce_seen);self.assertEqual(results[m][0].kl_seen,results['E0'][0].kl_seen)
            self.assertAlmostEqual(results[m][2]['terms']['D1']['ce'],ETAS[m]*results['E1'][2]['terms']['D1']['ce'])
    def test_screen_boundaries_selection_and_null(self):
        def metric(d1,d2,u,no,n,o,delta):return {'D1':{'harms':d1},'D2':{'harms':d2},'H_D':{'harms':d1+d2},'U':{'accuracy':u,'delta':delta},'H_NO':{'harms':no},'N':{'harms':n},'O':{'harms':o}}
        tr={'E0':metric(10,13,.6875,11,4,7,.2),'E025':metric(8,9,.6675,13,6,7,.2),'E05':metric(8,9,.6675,13,6,7,.2)}
        dv={'E0':metric(2,4,.58,5,4,1,.18),'E025':metric(2,4,.56,6,5,1,.16),'E05':metric(2,4,.56,6,5,1,.16)}
        self.assertTrue(screen(tr,dv,'E05')['passed']);self.assertEqual(decisions(tr,dv)['candidate'],'E025')
        dv['E025']['U']['accuracy']=.559;self.assertEqual(decisions(tr,dv)['candidate'],'E05')
        tr['E05']['U']['accuracy']=.6674;self.assertIsNone(decisions(tr,dv)['candidate'])
        self.assertEqual(decisions(tr,dv)['primary_comparisons'],['E05-E0','E05-E1'])
    def test_cluster_bootstrap_and_undefined_draws(self):
        base=[]
        for i in range(4):
            for c in ['U','N','O','D1','D2']:base.append(dict(sample_id=f'{i}_{c}',group_id=str(i),condition=c,em=i==0,f1=float(i==0),normalized_answer='yes' if i==0 else '',stop_reason='eos',abnormal=False))
        pred={m:copy.deepcopy(base) for m in METHODS}
        for r in pred['E0']:
            if r['condition'] in ['N','O']:r['em']=False
        s=statistics(base,pred,reps=1000,seed=2);v=s['metrics']['H_NO']['contrasts']['E05-E0'];self.assertEqual(v['estimate'],-1);self.assertIsNone(v['ci95'])
        draw=np.random.default_rng(2).integers(4,size=(1000,4));self.assertEqual(v['undefined_fraction'],float(np.all(draw!=0,axis=1).mean()));self.assertFalse(s['train_bootstrap'])
        self.assertEqual(list(s['metrics']['U.EM']['methods']),METHODS)
if __name__=='__main__':unittest.main()
