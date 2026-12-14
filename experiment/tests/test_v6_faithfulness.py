import copy,math,os,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from experiment.src.v6_faithfulness_metrics import norm,score_text,select_candidates,summary,harm_upper,exact_difference_bounds,paired_bootstrap
from experiment.src.prepare_v6_faithfulness import build_distractors,contains_answer,relation
from experiment.src.run_v6_faithfulness import schedule,update

class ProtocolTests(unittest.TestCase):
    def test_relation_does_not_confuse_sound_reproduction_with_voice_acting(self):
        self.assertNotEqual(relation('who made possible the first reproduction of the human voice on the phonograph?'),'actor')
        self.assertEqual(relation('who does the voice of marceline on adventure time?'),'actor')
    def test_exact_match_not_gold_substring(self):
        row={'condition':'U','answers':['The New York City']}
        self.assertTrue(score_text(row,'New York City.')['em'])
        self.assertFalse(score_text(row,'Probably New York City, but I am unsure.')['em'])
    def test_math_extract_does_not_require_marker(self):
        self.assertTrue(score_text({'condition':'GSM8K','answers':['1234']},'Calculation: 2 + 1232. Final answer is 1,234.')['em'])
    def test_no_correct_baseline_is_not_zero_harm(self):
        r=dict(sample_id='x',group_id='x',condition='N',em=False,f1=0.,normalized_answer='wrong',stop_reason='eos',abnormal=False)
        m=summary([r],[r]);self.assertIsNone(m['N']['H'])
    def test_zero_harm_confidence_not_degenerate(self):
        self.assertGreater(harm_upper(0,28),.05)
        self.assertLess(exact_difference_bounds([True]*20,[True]*20)[0],0)
    def test_schedule_keeps_u_and_pair_batches_identical(self):
        rows=[dict(sample_id=f'{i}:{c}',condition=c) for i in range(8) for c in ['U','N','O','D1','D2']]
        a=schedule(rows,'B3',42,20);b=schedule(rows,'B4',42,20);c=schedule(rows,'B6',42,20)
        self.assertEqual(a,b);self.assertEqual([x['U'] for x in a],[x['U'] for x in c])
        self.assertEqual(sum(len(v) for x in c for v in x.values()),160)
    def test_registered_selection_and_missing_match(self):
        def c(step,m,delta,h=.01):
            metrics={'U':dict(accuracy=.5+delta,delta=delta)}
            metrics.update({g:dict(accuracy=.6,delta=0.,H=h) for g in ['N','O']})
            return dict(step=step,multiplier=m,metrics=metrics)
        a=select_candidates([c(500,1,.1),c(1000,.5,.1),c(2000,2,.2)],['N','O'])
        self.assertEqual(a['operating']['step'],2000);self.assertEqual(a['matched']['multiplier'],.5)
        b=select_candidates([c(500,1,.02)],['N','O']);self.assertFalse(b['dev_feasible']);self.assertIsNone(b['matched'])
    def test_bootstrap_pairs_and_clusters(self):
        x=paired_bootstrap([0,0,1,1],[1,1,1,1],['a','a','b','b'],reps=500)
        self.assertEqual(x['clusters'],2);self.assertEqual(x['delta'],.5)
    def test_distractors_do_not_leak_alias(self):
        r=dict(group_id='a',question='who wrote the book alpha?',relation='author',original_answers=['Alice'],substituted_answers=['Berta'],original_context='Alpha is a lengthy fictional book about mountains. Alice wrote Alpha.')
        d=dict(group_id='b',question='who wrote the book gamma?',relation='author',original_answers=['Charles'],substituted_answers=['David'],original_context='Charles wrote Gamma about ocean voyages.')
        ds,pr=build_distractors(r,[r,d],True)
        self.assertTrue(all(not contains_answer(x,['Alice','Berta']) for x in ds.values()))
        self.assertNotIn('D3',ds)

    def test_masked_kl_uses_full_group_denominator(self):
        class Frozen:
            def parameters(self):return []
        class ToyRunner:
            def __init__(self):self.d=torch.nn.Parameter(torch.tensor([1.,0.]));self.model=Frozen()
            def ce(self,rs):return self.d[0].expand(len(rs))
            def kl(self,rs,base):return (2*self.d[0]).expand(len(rs))
            def encode(self,p):return [1]
            def target(self,t):return [1,2]
        r=ToyRunner();opt=torch.optim.AdamW([r.d],lr=.001,weight_decay=0)
        rows={k:dict(sample_id=k,prompt='x',answers=['a']) for k in ['u','n1','n2','o1','o2']}
        base={k:dict(em=k=='n1',completed_normally=True) for k in rows}
        b={'U':['u'],'N':['n1','n2'],'O':['o1','o2']}
        c={'learning_rate':.001,'final_learning_rate':.0001,'microbatch':2,'lambda_kl':1.}
        h=update(r,opt,b,rows,base,'B4',1,c,2)
        self.assertAlmostEqual(h['terms']['N']['kl'],1.)
        self.assertAlmostEqual(h['terms']['O']['kl'],0.)
        self.assertAlmostEqual(h['loss'],2.5)
        self.assertAlmostEqual(h['direction_norm'],1.,places=5)

class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import Gemma2Config,Gemma2ForCausalLM,PreTrainedTokenizerFast
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from experiment.src.v6_faithfulness_model import Runner
        torch.manual_seed(4);torch.set_num_threads(2)
        vocab={'<pad>':0,'<bos>':1,'<end_of_turn>':2,'<unk>':3,'user':4,'model':5,'question':6,'long':7,'Paris':8,'London':9,'answer':10,'one':11,'two':12}
        tok=Tokenizer(WordLevel(vocab,unk_token='<unk>'));tok.pre_tokenizer=Whitespace()
        fast=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token='<pad>',bos_token='<bos>',eos_token='<end_of_turn>',unk_token='<unk>')
        fast.padding_side='left';fast.chat_template="{{ bos_token }} user {{ messages[0]['content'] }} model"
        config=Gemma2Config(vocab_size=32,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,head_dim=16,max_position_embeddings=128,sliding_window=64,pad_token_id=0,bos_token_id=1,eos_token_id=2,query_pre_attn_scalar=16)
        model=Gemma2ForCausalLM(config).float().eval();model.requires_grad_(False);model.set_attn_implementation('eager')
        r=Runner.__new__(Runner);r.cfg={'max_prompt_tokens':64,'relative_beta':.1};r.device=torch.device('cpu');r.tokenizer=fast;r.model=model;r.module=model.model.layers[0];r.d=torch.nn.Parameter(torch.randn(32));r.d.data/=r.d.norm();r.beta=.5;r.encode_cache={};r.target_cache={};r.eos=[2];r.end_id=2;cls.r=r
        cls.rows=[dict(sample_id='a',group_id='a',condition='N',split='unit',prompt='question',answers=['Paris'],max_new_tokens=4),dict(sample_id='b',group_id='b',condition='N',split='unit',prompt='long question one two',answers=['London'],max_new_tokens=4)]
    def test_teacher_mask_prediction_positions(self):
        r=self.r;ys=[r.target('Paris'),r.target('London answer')];ids,attn,pos,mask=r.pack(self.rows,ys)
        self.assertEqual(mask.sum(1).tolist(),[2,3]);self.assertTrue(bool(mask[:,-1].all()))
        for i,y in enumerate(ys):self.assertEqual(int(mask[i].nonzero()[0]),ids.shape[1]-len(y))
    def test_ce_gradient_only_direction(self):
        r=self.r;r.d.grad=None;loss=r.ce(self.rows).mean();loss.backward()
        self.assertGreater(float(r.d.grad.norm()),0);self.assertTrue(all(p.grad is None for p in r.model.parameters()))
    def test_zero_control_kl_and_positive_control_gradient(self):
        r=self.r;base={x['sample_id']:{'generated_token_ids':r.target(x['answers'][0])} for x in self.rows}
        zero=r.kl(self.rows,base,0.);self.assertTrue(torch.allclose(zero,torch.zeros_like(zero),atol=1e-6))
        r.d.grad=None;k=r.kl(self.rows,base);self.assertTrue(bool((k>=-1e-7).all()));k.sum().backward();self.assertGreater(float(r.d.grad.norm()),0)
    def test_teacher_batch_padding_alignment(self):
        r=self.r;ys=[r.target(x['answers'][0]) for x in self.rows];zs,_=r.forward_answers(self.rows,ys)
        for row,y,z in zip(self.rows,ys,zs):
            solo,_=r.forward_answers([row],[y]);self.assertTrue(torch.allclose(z,solo[0],atol=2e-6))
    def test_no_hook_and_zero_are_identical(self):
        r=self.r;a,_=r.generate_batch(self.rows,None);b,_=r.generate_batch(self.rows,0.)
        self.assertEqual([x['generated_token_ids'] for x in a],[x['generated_token_ids'] for x in b])
        self.assertTrue(all(len(x['generated_token_ids'])<=4 for x in a))
    def test_generation_masks_only_last_prefill_and_active_decode(self):
        r=self.r;out,events=r.generate_batch(self.rows,1.,audit=True)
        first=torch.tensor(events[0]['mask']);self.assertEqual(first.sum(1).tolist(),[1,1]);self.assertTrue(bool(first[:,-1].all()))
        self.assertTrue(all(e['shape'][1]==1 for e in events[1:]))

if __name__=='__main__':unittest.main()
