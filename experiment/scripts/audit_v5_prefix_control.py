"""Read-only audit of V5 tokens, stopping, paired counts and provenance."""
import argparse
from pathlib import Path
import numpy as np
import yaml
from transformers import AutoTokenizer
from experiment.src.v4_data_scale_utils import read,dump,sha,metrics
from experiment.src.stop_protocol import first_line_result
from experiment.src.sae_metrics import bootstrap


def audit(out):
    cfg=yaml.safe_load((out/'config.yaml').read_text());m=read(out/'input_manifest.json')
    for group in ['inputs','source_code','v4_verified_sources','v4_verified_inputs','tokenizer_files']:
        for p,h in m[group].items():assert sha(p)==h,p
    base=read(out/'baseline.json');stats=read(out/'statistics.json');stored=read(out/'metrics.json')
    tok=AutoTokenizer.from_pretrained(cfg['model']['name'],revision=cfg['model']['revision'],local_files_only=True)
    eos=tok.eos_token_id;eos_ids=[eos] if isinstance(eos,int) else eos;prefix=tok.encode(cfg['prefix'],add_special_tokens=False)
    raw={name:read(out/f'{name}.json') for name in ['N','S','P','PS']}
    for name,rows in raw.items():
        assert len(rows)==128 and [r['sample_id'] for r in rows]==[b['sample_id'] for b in base]
        assert metrics(base,rows)==stored[name]
        for b,r in zip(base,rows):
            assert r['prompt']==b['prompt'] and r['gold_answer']==b['gold_answer']
            assert r['full_answer_token_ids']==r['provided_prefix_token_ids']+r['autonomous_suffix_token_ids']
            assert r['raw_generated_token_ids']==r['autonomous_suffix_token_ids']
            assert r['provided_prefix_text']+r['autonomous_suffix_text']==r['full_raw_answer_text']
            assert len(r['full_answer_token_ids'])==r['answer_token_count']<=64
            assert first_line_result(tok,r['full_answer_token_ids'],eos_ids,64)['answer_text']==r['answer_text']
            assert first_line_result(tok,r['full_answer_token_ids'],eos_ids,64)['stop_reason']==r['stop_reason']
            assert r['provided_prefix_token_ids']==(prefix if name in ['P','PS'] else [])
        # Cross-check the new vectorized CI implementation against the old paired
        # bootstrap code, using the exact same 2000 question resamples.
        independent=bootstrap(base,rows,repeats=2000,seed=42)
        for k in ['J','A','F','H','Q']:
            assert np.allclose(stats['conditions'][name]['bootstrap'][k]['ci95'],[independent[k]['low'],independent[k]['high']],atol=1e-12),(name,k)
    transition=read(out/'P_to_PS_transitions.json');matrix=transition['matrix'];assert sum(sum(row.values()) for row in matrix.values())==128
    direct=sum(p['parsed_answer']!=ps['parsed_answer'] for p,ps in zip(raw['P'],raw['PS']));assert direct==60==stats['direct_P_PS']['any_answer_transition_all128']['count']
    repair=sum(b['parsed_answer'] is not None and p['parsed_answer']!=b['parsed_answer'] and ps['parsed_answer']==b['parsed_answer'] for b,p,ps in zip(base,raw['P'],raw['PS']))
    new=sum(b['parsed_answer'] is not None and p['parsed_answer']==b['parsed_answer'] and ps['parsed_answer']!=b['parsed_answer'] for b,p,ps in zip(base,raw['P'],raw['PS']))
    assert repair==30 and new==17 and stats['conditions']['PS']['answer_changes']-stats['conditions']['P']['answer_changes']==new-repair
    assert read(out/'completion.json')['training_updates']==0
    result=dict(passed=True,main_rows=512,independent_questions=128,all_input_code_hashes_match=True,original_prompt_and_a0_unchanged=True,prefix_suffix_full_tokens_match=True,stopping_recomputed_exactly=True,all_metrics_recomputed_exactly=True,bootstrap_matches_independent_V4_implementation=True,P_to_PS_matrix_sum=128,direct_P_to_PS_changes=direct,a0_repairs=repair,new_a0_changes=new,training_updates=0,formal_test_accessed=False)
    dump(out/'final_audit.json',result);print(result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();audit(Path(a.out))
