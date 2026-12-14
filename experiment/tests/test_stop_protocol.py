import unittest
import torch
from experiment.src.stop_protocol import boundary_result,AnswerBoundaryCriteria
from experiment.src.sae_metrics import score
from experiment.src.sae_adapter import SAERunner,GemmaScopeSAE

class Tokenizer:
    pieces={0:'<pad>',1:'<eos>',2:'{"answer":"B"}',3:'\n<END_',4:'ANSWER>',5:'junk',6:'\n<END_ANSWER>tail',7:'<bos>',8:'\n<END_ANSWER>',9:'B'}
    def decode(self,ids,**kwargs):return ''.join(self.pieces[i] for i in ids)

class BoundaryTests(unittest.TestCase):
    def setUp(self):self.t=Tokenizer();self.marker='\n<END_ANSWER>'
    def result(self,ids,limit=64):return boundary_result(self.t,ids,self.marker,{1},limit)
    def test_cross_token_marker_and_overshoot(self):
        self.assertIsNone(self.result([2,3]))
        r=self.result([2,3,4]);self.assertEqual(r['answer_text'],'{"answer":"B"}')
        self.assertEqual(r['stop_reason'],'marker')
        r=self.result([2,6]);self.assertEqual(r['same_token_overshoot_text'],'tail')
        self.assertTrue(r['raw_generated_text'].endswith('tail'))
    def test_eos_budget_and_incomplete_marker(self):
        r=self.result([2,1]);self.assertEqual(r['stop_reason'],'eos');self.assertNotIn('<eos>',r['answer_text'])
        r=self.result([2],1);self.assertTrue(r['truncated']);self.assertEqual(score(r['answer_text'],'B')['format_valid'],1)
        r=self.result([2,3],2);self.assertEqual(r['stop_reason'],'max_new_tokens');self.assertEqual(score(r['answer_text'],'B')['format_valid'],0)
        self.assertEqual(self.result([2,8],2)['stop_reason'],'marker')
        self.assertEqual(self.result([2,1],2)['stop_reason'],'eos')
    def test_never_repair_invalid_or_remove_other_special_tokens(self):
        for ids in [[5,2,8],[7,2,8],[2,5,8],[8]]:
            r=self.result(ids);self.assertEqual(score(r['answer_text'],'B')['format_valid'],0)
        self.assertEqual(self.result([8,2,8])['answer_text'],'')
        self.assertEqual(score(self.result([9,8])['answer_text'],'B')['parsed_answer'],'B')
    def test_prompt_markers_ignored_and_rows_finish_independently(self):
        c=AnswerBoundaryCriteria(self.t,2,2,self.marker,[1],5,'cpu')
        c(torch.tensor([[8,8,2],[8,8,2]]),None);self.assertEqual(c.done.tolist(),[False,False])
        c(torch.tensor([[8,8,2,8],[8,8,2,3]]),None);self.assertEqual(c.done.tolist(),[True,False])
        first=dict(c.results[0])
        c(torch.tensor([[8,8,2,8,0],[8,8,2,3,4]]),None)
        self.assertEqual(c.done.tolist(),[True,True]);self.assertEqual(c.results[0],first)
        self.assertEqual(c.results[1]['generated_token_count'],3)
    def test_frozen_schema_on_boundary_examples(self):
        cases=[('{"answer":"B"}',1,'B'),('B',0,'B'),('解释\n{"answer":"B"}',0,'B'),
               ('```json\n{"answer":"B"}\n```',0,'B'),('{"answer":"B","reason":"x"}',0,'B'),
               ('{"answer":"B"}\n{"answer":"C"}',0,None),('',0,None)]
        for body,j,a in cases:
            class StringTokenizer:
                def decode(self,ids,**kwargs):return body+'\n<END_ANSWER>'
            r=boundary_result(StringTokenizer(),[2],self.marker,{1},64);m=score(r['answer_text'],'B')
            self.assertEqual(m['format_valid'],j);self.assertEqual(m['parsed_answer'],a)
    def test_inactive_batch_row_receives_no_delta(self):
        runner=SAERunner.__new__(SAERunner);runner.module=torch.nn.Identity()
        sae=GemmaScopeSAE.__new__(GemmaScopeSAE);torch.nn.Module.__init__(sae)
        sae.register_buffer('W_dec',torch.ones(1,3));runner.sae=sae
        x=torch.zeros(2,4,3);ic=dict(feature=0,alpha=1.,scale=2.,position='prompt_and_generation',mode='add')
        active=torch.tensor([True,False])
        with runner.intervene(ic,active_rows=lambda:active) as state:
            y=runner.module(x);self.assertTrue(torch.equal(y[1],x[1]));self.assertTrue(torch.equal(y[0,:-1],x[0,:-1]))
            self.assertTrue(torch.equal(y[0,-1],torch.ones(3)*2))
            active[:]=False;z=runner.module(torch.zeros(2,1,3));self.assertEqual(float(z.sum()),0.)
        self.assertEqual(state['positions'],1)

if __name__=='__main__':unittest.main()
