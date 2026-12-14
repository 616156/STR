import copy,unittest
from pathlib import Path
import torch,yaml
from experiment.src.stop_protocol import first_line_result,AnswerBoundaryCriteria
from experiment.src.behavior_objective_v2 import separated_terms,weighted_objective,conditional_decision_loss
from experiment.src.behavior_training_data import task_prompt
from experiment.src.data import MCQSample

class Tok:
    pieces={0:'<pad>',1:'<eos>',2:'\n',3:'\r\n',4:'B',5:'{"answer":"B"}',6:'invalid',7:'\nextra',8:'<bos>',9:'\n\n'}
    def decode(self,ids,**kwargs):return ''.join(self.pieces[i] for i in ids)

class V2Tests(unittest.TestCase):
    def test_online_line_stop_budget_eos_and_no_repair(self):
        t=Tok()
        for ids,answer in [([9,4,7],'B'),([5,3],'{"answer":"B"}'),([6,2],'invalid'),([8,5,2],'<bos>{"answer":"B"}')]:
            r=first_line_result(t,ids,{1},8);self.assertEqual(r['answer_text'],answer);self.assertEqual(r['stop_reason'],'first_nonempty_line')
        self.assertEqual(first_line_result(t,[4,7],{1},8)['same_token_overshoot_text'],'extra')
        self.assertIsNone(first_line_result(t,[2,4],{1},8))
        self.assertTrue(first_line_result(t,[2,4],{1},2)['truncated'])
        self.assertEqual(first_line_result(t,[4,1],{1},8)['answer_text'],'B')
        self.assertEqual(first_line_result(t,[9,1],{1},8)['answer_text'],'\n\n')
    def test_mixed_batch_freezes_first_line_records(self):
        c=AnswerBoundaryCriteria(Tok(),1,2,'\n',[1],4,'cpu','first_nonempty_line')
        c(torch.tensor([[2,4],[2,5]]),None)
        c(torch.tensor([[2,4,2],[2,5,6]]),None)
        self.assertEqual(c.active.tolist(),[False,True]);first=dict(c.results[0])
        c(torch.tensor([[2,4,2,0],[2,5,6,2]]),None)
        self.assertEqual(c.results[0],first);self.assertEqual(c.done.tolist(),[True,True])
    def test_invalid_value_has_gradient_even_with_correct_wrapping(self):
        # Vocabulary 0=start,1=wrap,2..5=A..D,6=illegal; answer position is deliberately not fixed to step3.
        logits=torch.full((1,3,7),-8.);logits[0,0,0]=8.;logits[0,1,6]=8.;logits[0,2,1]=8.;logits.requires_grad_()
        q=torch.tensor([[.7,.1,.1,.1]]).log()
        terms,_=separated_terms(logits,[[0,2,1]],[[True,False,True]],[2,3,4,5],q)
        self.assertLess(float(terms['wrap']),.001);self.assertGreater(float(terms['legal']),10.)
        weighted_objective(terms,{'legal':1,'decision':1,'answer':1}).backward()
        self.assertGreater(logits.grad[0,1,6],0);self.assertLess(logits.grad[0,1,2],0)
    def test_startup_retention_does_not_force_letter_mass(self):
        logits=torch.tensor([[2.,1.,0.,-1.,0.]])
        q=logits[:,:4].log_softmax(-1)
        changed=logits.clone();changed[:,:4]-=20.;changed.requires_grad_()
        loss=conditional_decision_loss(changed,q,[0,1,2,3])
        self.assertAlmostEqual(float(loss.detach()),0.,places=6)
        loss.backward();self.assertAlmostEqual(float(changed.grad[0,4]),0.,places=6)
    def test_main_prompt_no_json_no_demo_and_new_boundary(self):
        cfg=yaml.safe_load(Path('experiment/configs/sae_train_pilot.yaml').read_text());cfg['protocol_version']='answer_line_v2';cfg['stop']['literal']='\n'
        sample=MCQSample('x','Which is prime?',dict(zip('ABCD',['4','5','6','8'])),'B','test')
        main=task_prompt(sample,cfg)
        self.assertNotIn('JSON',main);self.assertNotIn('<END_ANSWER>',main);self.assertEqual(main.count('问题：'),1)
        self.assertIn('只输出一行',main);self.assertNotIn('<END_ANSWER>',task_prompt(sample,cfg,'strong'))
if __name__=='__main__':unittest.main()
