import copy,json,tempfile,unittest
from pathlib import Path
import yaml
from experiment.src.behavior_run_guards import check_protocol_gate,ensure_preparation_compatible
from experiment.src.debug_behavior_sae import FirstAnswerLine

class FakeTokenizer:
    eos_token_id=999
    def decode(self,ids,**kwargs):return ''.join(chr(i) if i!=999 else '<eos>' for i in ids)

class GuardsTests(unittest.TestCase):
    def test_actual_failed_protocol_rejected(self):
        cfg={'protocol_gate':{'min_completion_rate':.9,'min_extractable_rate':.8,'max_baseline_json':.9}}
        with self.assertRaises(ValueError):check_protocol_gate(cfg,{'completion_rate':7/24,'baseline_extractable':18/24,'J':0.})
        self.assertTrue(check_protocol_gate(cfg,{'completion_rate':1.,'baseline_extractable':1.,'J':0.})['passed'])
    def test_waiver_requires_reason(self):
        with self.assertRaises(ValueError):check_protocol_gate({'protocol_gate':{'enabled':False}}, {})
    def test_config_cache_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);cfg={'seed':1};ensure_preparation_compatible(p,cfg);(p/'config.yaml').write_text(yaml.safe_dump(cfg))
            ensure_preparation_compatible(p,cfg)
            with self.assertRaises(ValueError):ensure_preparation_compatible(p,{'seed':2})
            contract=json.loads((p/'preparation_contract.json').read_text());contract['preparation_source_sha256']['experiment/src/model.py']='modified';(p/'preparation_contract.json').write_text(json.dumps(contract))
            with self.assertRaises(ValueError):ensure_preparation_compatible(p,cfg)
    def test_line_rule_no_json_dependency(self):
        tok=FakeTokenizer()
        for body in ['B','{"answer":"B"}','not a valid answer']:
            ids=list(map(ord,'\n\n'+body+'\nignored'))
            r=FirstAnswerLine.parse(tok,ids);self.assertEqual(r['answer_text'],body);self.assertEqual(r['stop_reason'],'first_nonempty_line')
        self.assertIsNone(FirstAnswerLine.parse(tok,list(map(ord,'\nB'))))
        self.assertEqual(FirstAnswerLine.parse(tok,[ord('B'),999])['answer_text'],'B')
if __name__=='__main__':unittest.main()
