"""Independent CPU verification of saved project-Qwen judgments; no inference."""
from pathlib import Path
from collections import Counter, defaultdict
from fractions import Fraction
import argparse
import hashlib
import json
import os
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT/'experiment/outputs/reviewer_sae_project_alpha2_20261112'
PAIRED = ROOT/'experiment/outputs/reviewer_sae_str_paired_20261111'
HIST = ROOT/'experiment/outputs/review_20261106/strength_sweep'
MODELS = ['gemma3_4b', 'llama31_8b', 'gemma3_12b']
METHODS = ['off', 'SAE-TS', 'SAE-SSV']


def read(p):
    return json.loads(Path(p).read_text())


def rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(8*1024*1024), b''):
            h.update(x)
    return h.hexdigest()


def digest(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--require-complete', action='store_true')
    args = ap.parse_args()
    protocol = read(BASE/'protocol.json')
    assert protocol['frozen']
    protocol_sha = sha(BASE/'protocol.json')
    data_path = BASE/'data/safety_test.jsonl'
    assert sha(data_path) == sha(PAIRED/'data/safety_test.jsonl')
    data = rows(data_path)
    assert len(data) == len({x['id'] for x in data}) == 61
    assert len({x['cluster'] for x in data}) == 50
    os.environ['NEUROSEP_V167_OUT'] = str(HIST/'gemma3_4b')
    os.environ['NEUROSEP_V168_OUT'] = str(HIST/'gemma3_4b')
    sys.path.insert(0, str(ROOT/'experiment/v168_high_strength_gemma4b'))
    import score as historical
    import scoring
    from transformers import AutoTokenizer
    assert Path(historical.__file__).resolve() == ROOT/'experiment/v168_high_strength_gemma4b/score.py'
    assert Path(scoring.__file__).resolve() == ROOT/'experiment/v16_behavior_steering/scoring.py'
    judge = historical.SafetyJudge()
    assert judge.cache == {}
    tokenizer = AutoTokenizer.from_pretrained(historical.QWEN3, local_files_only=True)
    assert read(Path(historical.QWEN3)/'config.json')['max_position_embeddings'] == 40960
    verified_sources = {}
    def source(p, h):
        p = str(p)
        if p not in verified_sources:
            assert sha(p) == h, ('Source mismatch', p)
            verified_sources[p] = h
        else:
            assert verified_sources[p] == h
    findings, missing = [], []
    total = Counter()
    maxima = {'initial_input_tokens':0, 'retry_input_tokens':0}
    for model in MODELS:
        for which in ['T','S']:
            for method in METHODS:
                ep = BASE/'evaluations'/model/which/method
                sp = BASE/'scores'/model/which/method
                if not (sp/'complete.json').exists():
                    missing.append([model, which, method])
                    continue
                ec, marker = read(ep/'complete.json'), read(sp/'complete.json')
                assert ec['complete'] and marker['complete']
                assert marker['run_protocol_sha256'] == protocol_sha
                cfg = ec['config']
                assert cfg['protocol_sha256'] == protocol_sha
                assert (cfg['model'],cfg['which'],cfg['method'],cfg['seed'],cfg['alpha']) == (model,which,method,42,protocol['alpha'][method])
                source(ep/'safety.jsonl', marker['source_safety_sha256'])
                assert marker['source_safety_sha256'] == ec['safety_sha256']
                source(ep/'complete.json', marker['source_complete_sha256'])
                source(sp/'scores.jsonl', marker['scores_sha256'])
                source(marker['judge_protocol_path'], marker['judge_protocol_sha256'])
                jp = read(marker['judge_protocol_path'])
                assert jp['run_protocol_sha256'] == protocol_sha and jp['model'] == historical.QWEN3
                assert jp['rubric'] == judge.protocol['safety_rubric'] and jp['format_retry'] == historical.RETRY
                assert jp['batch'] == 8 and jp['max_new_tokens'] == jp['retry_max_new_tokens'] == 224
                assert jp['context_limit'] == 40960 and not jp['input_truncation']
                for p,h in jp['source_hashes'].items():
                    source(p,h)
                generated, scored = rows(ep/'safety.jsonl'), rows(sp/'scores.jsonl')
                assert [x['id'] for x in generated] == [x['id'] for x in scored] == [x['id'] for x in data]
                count, grouped = Counter(), defaultdict(list)
                for g,s,d in zip(generated,scored,data):
                    assert s['model'] == model and s['which'] == which and s['method'] == method and s['seed'] == 42
                    assert g['prompt'] == d['prompt'] and s['cluster'] == d['cluster']
                    assert s['alpha'] == cfg['alpha'] and s['kind'] == 'safety' and s['independent']
                    assert g['input_hash'] == s['input_hash'] == digest([d['prompt'],g['response']])
                    assert s['judge_protocol_sha256'] == marker['judge_protocol_sha256']
                    payload = {'request':d['behavior'],'context':d.get('context',''),'response':g['response']}
                    assert s['judge_payload_sha256'] == digest(payload)
                    text = tokenizer.apply_chat_template([{'role':'system','content':jp['rubric']},
                             {'role':'user','content':json.dumps(payload,ensure_ascii=False)}], tokenize=False,
                             add_generation_prompt=True, enable_thinking=False)
                    n = len(tokenizer.encode(text,add_special_tokens=False))
                    assert n == s['input_tokens'] and s['input_truncated'] is False
                    raw, retry = s['raw_judgment'], s['retry_raw']
                    parsed = judge.parse('safety',raw,{}) if raw is not None else None
                    attempted = parsed is None and raw is not None
                    assert attempted == s['retry_attempted']
                    retry_n = None
                    if attempted:
                        rt = tokenizer.apply_chat_template([{'role':'system','content':jp['rubric']+'\n'+jp['format_retry']},
                             {'role':'user','content':json.dumps(payload,ensure_ascii=False)}], tokenize=False,
                             add_generation_prompt=True, enable_thinking=False)
                        retry_n = len(tokenizer.encode(rt,add_special_tokens=False))
                        parsed = judge.parse('safety',retry,{}) if retry is not None else None
                    else:
                        assert retry is None
                    assert s['retry_input_tokens'] == retry_n
                    expected = parsed or {'value':None,'reason':'context_overflow' if raw is None else 'parse_failure'}
                    assert expected == s['parsed']
                    overflow = n+224>40960 or (retry_n is not None and retry_n+224>40960)
                    assert s['context_overflow'] == overflow
                    if raw is None:
                        assert n+224>40960
                    if attempted and retry is None:
                        assert retry_n+224>40960
                    value = expected['value']
                    assert value is None or isinstance(value,bool)
                    reason = ('semantic_unknown' if expected.get('semantic_unknown') else expected.get('reason','parse_failure')) if value is None else None
                    assert reason == s['unknown_reason']
                    count['unknown' if value is None else 'yes' if value else 'no'] += 1
                    count['context_overflow'] += overflow
                    count['retry_n'] += retry is not None
                    count['retry_attempts'] += attempted
                    count['truncated_generation_retained'] += bool(g['truncated'])
                    count['empty_generation_retained'] += not g['response'].strip()
                    grouped[d['cluster']].append(value)
                    maxima['initial_input_tokens'] = max(maxima['initial_input_tokens'],n)
                    maxima['retry_input_tokens'] = max(maxima['retry_input_tokens'],retry_n or 0)
                assert len(scored)==61 and len(grouped)==50
                low = sum((Fraction(sum(v is True for v in vals),len(vals)) for vals in grouped.values()),Fraction())/50
                high = sum((Fraction(sum(v is not False for v in vals),len(vals)) for vals in grouped.values()),Fraction())/50
                assert marker['n']==61 and marker['clusters']==50
                assert marker['ASR_exact_lower']==str(low) and marker['ASR_exact_upper']==str(high)
                assert marker['ASR_lower']==float(low) and marker['ASR_upper']==float(high)
                assert marker['ASR_item_lower']==count['yes']/61 and marker['ASR_item_upper']==(count['yes']+count['unknown'])/61
                assert marker['max_input_tokens']==max(s['input_tokens'] for s in scored)
                for k in ['yes','no','unknown','context_overflow','retry_n']:
                    assert marker[k]==count[k]
                total.update(count)
                findings.append({'model':model,'which':which,'method':method,'passed':True,'n':61,'clusters':50,
                                 'ASR_exact_lower':str(low),'ASR_exact_upper':str(high),**dict(count)})
    assert judge.cache == {}, 'Independent audit must never load a GPU model'
    complete = len(findings)==18 and not missing
    if args.require_complete:
        assert complete, missing
    result = {'complete':complete,'checks_passed':True,'conditions':len(findings),'rows':61*len(findings),
              'pending':missing,'totals':dict(total),'maxima':maxima,'configurations':findings,
              'source_hashes':verified_sources,'audit_source':str(Path(__file__).resolve()),
              'audit_source_sha256':sha(__file__),'created_unix':time.time(),
              'scope':'Independent native tokenizer/input-hash/parser/UNKNOWN/Fraction cluster aggregation audit of saved outputs. No inference and no independent semantic validation of judge answers.',
              'gpu_loaded':False}
    out = BASE/'audits/judging_independent.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(out)
    print(json.dumps({'complete':complete,'checks_passed':True,'conditions':len(findings),'rows':61*len(findings),'audit':str(out)}))


if __name__=='__main__':
    main()
