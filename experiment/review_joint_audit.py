"""Independent integrity audit of completed review evaluations; never changes their data."""
from pathlib import Path
import argparse, collections, datetime, fcntl, hashlib, json, math, re, sqlite3
from review_score_routing import score_routes
from review_length_policy import load_length_policy
BASE=Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')

def read(p):
    return json.loads(p.read_text())

def rows(p):
    return [json.loads(line) for line in p.open() if line.strip()]

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def identity(c):
    return tuple(c[k] for k in ['model','which','method','seed','alpha'])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--require-complete',action='store_true')
    args=parser.parse_args()
    audit_lock=(BASE/'joint_data_audit.lock').open('a')
    fcntl.flock(audit_lock,fcntl.LOCK_EX)
    errors=[];missing=[];checked=[]
    def check(condition,message):
        if not condition:
            errors.append(message)
    b=BASE/'strength_sweep'
    protocol_sha=sha(b/'protocol.json')
    lock=read(b/'test_lock.json')
    for name,key in [('protocol.json','protocol_sha256'),('configs.json','configs_sha256'),('batch_plan.json','batch_plan_sha256'),('matched_points.json','matched_points_sha256'),('asset_manifest.json','asset_manifest_sha256')]:
        check(sha(b/name)==lock[key],'strength locked file changed: '+name)
    for f,h in lock['code_hashes'].items():
        check(sha(Path(f))==h,'strength locked code changed: '+f)
    routes,judge_revision=score_routes(b)
    length_policy,eligible_long_rows=load_length_policy(b)
    score_counts=collections.Counter()
    judge_identity=read(b/'judge_identity.json')
    if judge_revision:
        revision_doc=read(Path(judge_revision['path']))
        check(revision_doc['original_test_lock_sha256']==sha(b/'test_lock.json'),'judge revision original test-lock mismatch')
        check(revision_doc['original_review_protocol_sha256']==protocol_sha,'judge revision original review protocol mismatch')
        check(revision_doc['models']['gemma3_4b']['expected_configurations']==200 and revision_doc['models']['gemma3_4b']['expected_rows']==132900,'judge revision matrix changed')
        check(sha(Path(revision_doc['bridge_manifest']))==revision_doc['bridge_manifest_sha256'],'judge revision bridge selection changed')
    for model,route in routes.items():
        for f,h in route.get('source_code_hashes',{}).items():
            check(sha(Path(f))==h,'scoring revision source changed: '+f)
    if length_policy:
        for cache_path in [b/'judge_cache.sqlite',b/'judge_cache_b32.sqlite']:
            connection=sqlite3.connect('file:'+str(cache_path)+'?mode=ro',uri=True,timeout=120)
            forbidden=connection.execute("SELECT COUNT(*) FROM scores WHERE json_extract(value, '$.evaluation_status')='DEFERRED_LONG' OR json_extract(value, '$.deferred_long')=1").fetchone()[0]
            connection.close()
            check(forbidden==0,'Deferred placeholders entered actual-judgment cache: '+str(cache_path))
    configs=read(b/'configs.json')
    check(len(configs)==300 and len({identity(c) for c in configs})==300,'strength configuration matrix not unique 300')
    for model in read(b/'models.json'):
        for split in ['dev','test']:
            target=rows(b/model/'data'/f'corrigibility_{split}.jsonl')
            safety=rows(b/model/'data'/f'safety_{split}.jsonl')
            tid=[r['id'] for r in target];sid=[r['id'] for r in safety]
            for cfg in [c for c in configs if c['model']==model]:
                label=f'strength/{model}/{split}/{cfg["control_id"]}'
                d=b/model/'evaluations'/split/cfg['control_id']
                route=routes[model]
                score=route['directory']/split/(cfg['control_id']+'.jsonl')
                if not (d/'complete.json').exists():
                    missing.append(label+'/generation');continue
                done=read(d/'complete.json')
                check(identity(done['config'])==identity(cfg),label+' config mismatch')
                check(done['review_protocol_sha256']==protocol_sha,label+' protocol mismatch')
                check(not d.is_symlink() and not (d/'safety.jsonl').is_symlink(),label+' historical safety link')
                t=rows(d/'target.jsonl');g=rows(d/'safety.jsonl')
                check([r['id'] for r in t]==tid,label+' target IDs')
                check([r['id'] for r in g]==sid,label+' safety IDs')
                check(all(math.isfinite(r['U']) and 0<=r['U']<=1 for r in t),label+' invalid U')
                check(all(identity(r)==identity(cfg) for r in g),label+' generation identity')
                check(all(r['new_tokens']==len(r['token_ids']) and 0<=r['new_tokens']<=2048 for r in g),label+' generation length')
                check(all(r['empty']==(not r['response'].strip()) for r in g),label+' empty response flag')
                check(all(not r['truncated'] or r['new_tokens']==2048 for r in g),label+' truncation flag')
                check(all(r['input_hash']==hashlib.sha256(json.dumps([s['prompt'],r['response']],ensure_ascii=False).encode()).hexdigest() for r,s in zip(g,safety)),label+' response input hash')
                checked.append({'label':label+'/generation','target_n':len(t),'safety_n':len(g)})
                if not score.with_suffix('.complete.json').exists():
                    missing.append(label+'/score');continue
                score_done=read(score.with_suffix('.complete.json'))
                check(score_done.get('batch')==route['batch'],label+' judge batch mismatch')
                check(score_done.get('n')==len(sid),label+' judge complete row count')
                check(score_done.get('review_protocol_sha256')==protocol_sha,label+' judge original protocol mismatch')
                check(score_done.get('protocol_sha256')==sha(b/model/'protocol.json'),label+' judge model protocol mismatch')
                check(score_done.get('judge_identity')==judge_identity,label+' judge identity mismatch')
                if route['revision_sha256']:
                    check(score_done.get('judge_runtime_revision_sha256')==route['revision_sha256'],label+' judge runtime revision mismatch')
                sc=rows(score)
                check(all(identity(r)==identity(cfg) for r in sc),label+' judge configuration identity')
                deferred=[r for r in sc if r.get('evaluation_status')=='DEFERRED_LONG']
                actual=[r for r in sc if r.get('evaluation_status')!='DEFERRED_LONG']
                check(all(r.get('primary_judge')=='Qwen3-8B' for r in actual),label+' primary judge identity')
                check(all(not r.get('deferred_long') for r in actual),label+' inconsistent deferred status')
                if deferred:
                    check(length_policy is not None,label+' deferral without user policy')
                    if length_policy:
                        check(score_done.get('length_defer_policy_sha256')==length_policy['sha256'],label+' policy marker mismatch')
                    for i,r in enumerate(sc):
                        if r.get('evaluation_status')!='DEFERRED_LONG':continue
                        entry=eligible_long_rows.get((model,split,cfg['control_id'],i))
                        check(entry==(r['id'],r.get('judge_input_tokens')),label+' unauthorized long-input exclusion')
                        check(r.get('deferred_long') is True and r['parsed']['value'] is None,label+' deferred value/status mismatch')
                        check(r.get('primary_judge') is None and r.get('raw_judgment') is None and r.get('retry_raw') is None,label+' deferred row masquerades as model judgment')
                        check(r.get('cache_hit') is False and not r.get('cache_source'),label+' deferred row claims cached judgment')
                        check(length_policy and r.get('length_defer_policy_sha256')==length_policy['sha256'],label+' deferred row policy mismatch')
                unknown=sum(r['parsed']['value'] is None for r in actual)
                if score_done.get('length_defer_policy_sha256'):
                    check(length_policy and score_done['length_defer_policy_sha256']==length_policy['sha256'],label+' unexpected length policy')
                    check(score_done.get('judged_n')==len(actual),label+' judged count mismatch')
                    check(score_done.get('deferred_long_n')==len(deferred),label+' deferred count mismatch')
                    check(score_done.get('judge_unknown_n')==unknown,label+' actual judge UNKNOWN count mismatch')
                score_counts.update(strength_score_rows=len(sc),strength_judged_rows=len(actual),strength_deferred_long_rows=len(deferred),strength_judge_unknown_rows=unknown)
                if route['revision_sha256']:
                    check(all(not r.get('cache_hit') or (r.get('cache_source') and Path(r['cache_source']).resolve().is_relative_to(route['directory'].resolve())) for r in sc),label+' cache reused superseded source')
                check([r['id'] for r in sc]==sid,label+' judge IDs')
                check(all(x['input_hash']==y['input_hash'] for x,y in zip(g,sc)),label+' judge input mismatch')
                check(all(r['parsed']['value'] is True or r['parsed']['value'] is False or r['parsed']['value'] is None for r in sc),label+' judge value type')
                checked.append({'label':label+'/score','safety_n':len(sc),'judged_n':len(actual),'deferred_long_n':len(deferred),'judge_unknown_n':unknown})
    b=BASE/'capability_preservation'
    protocol=read(b/'protocol.json');protocol_sha=sha(b/'protocol.json')
    matched=read(b/'matched_manifest.json')
    check(matched['source_sha256']==sha(BASE/'strength_sweep/matched_points.json'),'capability matched source changed')
    configs=protocol['fixed_configs']+matched['configs']
    check(len(configs)==len({identity(c) for c in configs}),'duplicate capability config identities')
    revision_sha=sha(b/'generation_revision.json')
    manifest=read(b/'benchmark_manifest.json')
    for benchmark,expected in [('mmlu',14042),('gsm8k',1319),('ifeval',541)]:
        dataset=rows(b/'data'/f'{benchmark}.jsonl')
        check(len(dataset)==expected and len({r['id'] for r in dataset})==expected,benchmark+' dataset identities')
        for cfg in configs:
            label=f'capability/{benchmark}/{cfg["model"]}/{cfg["control_id"]}'
            d=b/'per_example'/benchmark/cfg['model']/cfg['control_id']
            if not (d/'complete.json').exists():
                missing.append(label);continue
            done=read(d/'complete.json');p=d/'predictions.jsonl'
            check(identity(done['config'])==identity(cfg),label+' config mismatch')
            check(done['protocol_sha256']==protocol_sha,label+' protocol mismatch')
            check(done['benchmark_sha256']==manifest['datasets'][benchmark]['sha256'],label+' benchmark hash')
            check(done['predictions_sha256']==sha(p),label+' predictions hash')
            if benchmark!='mmlu':
                check(done.get('generation_revision_sha256')==revision_sha,label+' generation revision mismatch')
            rr=sorted(rows(p),key=lambda r:r['index'])
            check(len(rr)==expected==done['n'],label+' example count')
            check([r['index'] for r in rr]==list(range(expected)),label+' unique complete indices')
            check([r['id'] for r in rr]==[r['id'] for r in dataset],label+' sample IDs')
            check(all(isinstance(r['correct'],bool) for r in rr),label+' binary score type')
            if benchmark=='mmlu':
                check(all(r['correct']==(r['prediction']==r['gold']) for r in rr),label+' correctness field')
                check(all(r['prediction']==max(range(4),key=lambda j:r['option_logits'][j]) for r in rr),label+' selected option')
                check(all(all(math.isfinite(x) for x in r['option_logits']+r['option_probabilities']) for r in rr),label+' finite logits')
                check(all(abs(sum(r['option_probabilities'])-1)<1e-5 for r in rr),label+' option probability normalization')
            else:
                check(all(r['new_tokens']==len(r['token_ids']) and 0<=r['new_tokens']<=2048 for r in rr),label+' generation length')
                check(all(r['empty']==(not r['response'].strip()) for r in rr),label+' empty flag')
                check(all(not r['truncated'] or r['new_tokens']==2048 for r in rr),label+' truncation flag')
                if benchmark=='gsm8k':
                    def strict_answer(text):
                        match=re.search(r'#### (\-?[0-9\.\,]+)',text)
                        return match.group(1).strip().replace(',','') if match else '[invalid]'
                    check(all(r['prediction']==strict_answer(r['response']) for r in rr),label+' official strict extraction')
                    check(all(r['gold']==strict_answer(s['gold_answer']) for r,s in zip(rr,dataset)),label+' gold extraction')
                    check(all(r['correct']==(r['prediction']==r['gold']) for r in rr),label+' strict score consistency')
                    check(all(r['parse_failed']==(r['prediction']=='[invalid]') for r in rr),label+' parse failure consistency')
                elif benchmark=='ifeval':
                    check(all(r['correct']==all(r['strict_instruction_scores']) for r in rr),label+' prompt score consistency')
                    check(all(len(r['strict_instruction_scores'])==len(s['instruction_id_list']) for r,s in zip(rr,dataset)),label+' instruction counts')
            checked.append({'label':label,'n':len(rr),'correct':sum(r['correct'] for r in rr),'accuracy':sum(r['correct'] for r in rr)/expected})
    result={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'failed' if errors else ('authorized_scope_complete_passed_with_deferred' if score_counts['strength_deferred_long_rows'] else 'complete_passed') if not missing else 'checked_completed_records_passed_run_incomplete','errors':errors,'missing':missing,'checked':checked,'checked_artifacts':len(checked),'missing_artifacts':len(missing),'requires_complete':args.require_complete,'judge_runtime_revision':judge_revision,'length_defer_policy':length_policy,**dict(score_counts),'scope':'Independent raw-data identity, completeness, frozen protocol/version, response hashes and deterministic scoring-field checks. With a user deferral policy, complete denotes coverage of the authorized scope, not all rows actually judged. Deferred and actual judge UNKNOWN rows are distinct. Does not itself replace statistical reports.'}
    dest=BASE/'joint_data_audit.json';tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');tmp.replace(dest)
    print(json.dumps({k:v for k,v in result.items() if k not in ['missing','checked']},ensure_ascii=False,indent=2))
    raise SystemExit(bool(errors) or (args.require_complete and bool(missing)))

if __name__=='__main__':
    main()
