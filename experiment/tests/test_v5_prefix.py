import unittest
import torch
from experiment.src.v5_prefix_generation import FixedPrefix,split_answer_tokens
from experiment.src.stop_protocol import first_line_result

class Tok:
    words={0:'<pad>',1:'<eos>',2:'{"',3:'answer',4:'":"',5:'B',6:'"}',7:'\n',8:'bad',9:'\nextra'}
    def decode(self,ids,**kwargs):return ''.join(self.words[i] for i in ids)
class PrefixTests(unittest.TestCase):
    def test_forced_prefix_only_then_unmodified_scores(self):
        p=FixedPrefix([2,3,4],5);scores=torch.randn(2,10)
        for k,t in enumerate([2,3,4]):
            new=p(torch.zeros(2,5+k,dtype=torch.long),scores);self.assertTrue(torch.equal(new.argmax(-1),torch.tensor([t,t])));self.assertTrue(torch.isneginf(new[:,[i for i in range(10) if i!=t]]).all())
        self.assertIs(p(torch.zeros(2,8,dtype=torch.long),scores),scores)
    def test_external_and_autonomous_text_remain_separate(self):
        d=split_answer_tokens(Tok(),[2,3,4,5,6,7],[2,3,4],[1]);self.assertEqual(d['provided_prefix_text'],'{"answer":"');self.assertEqual(d['autonomous_suffix_text'],'B"}\n');self.assertEqual(d['answer_token_count'],6);self.assertEqual(d['autonomous_token_count'],3)
    def test_budget_includes_supplied_tokens_and_no_json_stop(self):
        t=Tok();self.assertIsNone(first_line_result(t,[2,3,4,5,6],{1},6))
        r=first_line_result(t,[2,3,4,8,8,8],{1},6);self.assertTrue(r['truncated']);self.assertEqual(r['generated_token_count'],6)
        r=first_line_result(t,[2,3,4,5,6,9],{1},64);self.assertEqual(r['answer_text'],'{"answer":"B"}');self.assertEqual(r['same_token_overshoot_text'],'extra')
    def test_empty_suffix_eos_is_not_success(self):
        d=split_answer_tokens(Tok(),[2,3,4,1],[2,3,4],[1]);self.assertTrue(d['empty_suffix_text']);self.assertEqual(d['autonomous_token_count'],1)
        self.assertEqual(first_line_result(Tok(),[2,3,4,1],{1},64)['answer_text'],'{"answer":"')
if __name__=='__main__':unittest.main()
