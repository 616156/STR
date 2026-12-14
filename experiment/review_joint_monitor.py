"""Read-only compact monitoring for the two review experiments."""
from pathlib import Path
import json, time, subprocess, collections, argparse
from review_score_routing import score_routes
BASE = Path('/home/hnyu/NeuroSep/experiment/outputs/review_20261106')

def read(p):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def tail(p, size=2400):
    try:
        with p.open('rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell()-size))
            return f.read().decode('utf-8', errors='replace').split('\n')[-5:]
    except FileNotFoundError:
        return []

def main():
    now=time.time()
    result={'utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now))}
    strength=BASE/'strength_sweep'
    sm={'expected_config_split_evaluations':600,'expected_safety_generations':398700}
    counts=collections.Counter()
    for p in strength.glob('*/evaluations/*/*/complete.json'):
        counts[p.relative_to(strength).parts[0]+'/'+p.relative_to(strength).parts[2]]+=1
    sm['complete_generation_by_model_split']=dict(counts)
    sm['complete_generations']=sum(counts.values())
    routes,revision=score_routes(strength)
    sm['judge_runtime_revision']=revision
    sm['completed_scores_by_model']={m:sum(1 for _ in v['directory'].glob('*/*.complete.json')) for m,v in routes.items()}
    sm['completed_scores']=sum(sm['completed_scores_by_model'].values())
    marker_counts=collections.Counter()
    for route in routes.values():
        for path in route['directory'].glob('*/*.complete.json'):
            marker=read(path) or {}
            n=marker.get('n',0);deferred=marker.get('deferred_long_n',0)
            marker_counts.update(records=n,judged=marker.get('judged_n',n),deferred=deferred,configurations_with_deferred=int(deferred>0))
    sm['completed_marker_counts']=dict(marker_counts)
    sm['length_defer_policy_frozen']=(strength/'length_defer_policy_lock.json').exists()
    sm['superseded_scores_preserved']=sum(1 for _ in (strength/'gemma3_4b/scores').glob('*/*.complete.json')) if revision else 0
    sm['queue']=read(strength/'queue_status.json')
    sm['length_defer_policy_active']=bool(marker_counts['deferred']) or any(any(str(a).endswith(('score_deferred.py','sensitivity_score_deferred.py')) for a in j.get('argv',[])) for j in (sm['queue'] or {}).get('active',{}).values())
    sm['attention']=read(strength/'attention_needed.json')
    sm['historical_failure_count']=sum(len((read(p) or {}).get('attempt_history',[])) for p in (strength/'jobs').glob('*.json'))
    sm['quarantined_jobs']=[p.stem for p in (strength/'quarantined_jobs').glob('*.json')]
    sm['numerical_failure_records']=[str(p.relative_to(strength)) for p in strength.glob('*/failures/*.json')]
    matching=read(strength/'matched_points.json')
    sm['dev_matching']=matching['counts'] if matching else None
    sm['final_complete']=read(strength/'complete.json')
    if sm['queue']:
        for g,j in sm['queue'].get('active',{}).items():
            j['recent_output']=tail(strength/'logs'/(j['id']+'.log'))
    result['strength']=sm
    cap=BASE/'capability_preservation'
    protocol=read(cap/'protocol.json') or {}
    matched=read(cap/'matched_manifest.json') or {}
    expected=len(protocol.get('fixed_configs',[]))+len(matched.get('configs',[]))
    cm={'expected_evaluations':3*expected,'configurations_per_benchmark':expected}
    counts=collections.Counter()
    for p in cap.glob('per_example/*/*/*/complete.json'):
        z=p.relative_to(cap).parts
        counts[z[1]+'/'+z[2]]+=1
    cm['complete_by_benchmark_model']=dict(counts)
    cm['complete']=sum(counts.values())
    cm['progress']={}
    for p in cap.glob('progress/gpu*.json'):
        d=read(p)
        if d:
            d['age_seconds']=round(now-d.get('time',now),1)
            cm['progress'][p.stem]=d
    live=read(cap/'scheduler_live_status.json') or {}
    cm['scheduler']=live or read(cap/'scheduler_progress.json')
    cm['scheduler_source']='scheduler_live_status.json' if live else 'scheduler_progress.json'
    if cm['scheduler']:
        cm['scheduler']['age_seconds']=round(now-cm['scheduler'].get('time',now),1)
    cm['generation_revision_frozen']=(cap/'generation_revision.json').exists()
    recovery=read(cap/'automatic_recovery_ledger.json') or {}
    cm['historical_failure_count']=len(live.get('historical_pre_recovery_failures',[]))+sum(len(v.get('events',[])) for v in recovery.get('jobs',{}).values())
    cm['quarantined_jobs']=[k for k,v in recovery.get('jobs',{}).items() if v.get('quarantined')]
    result['capability']=cm
    try:
        result['gpus']=subprocess.check_output(['nvidia-smi','--query-gpu=index,utilization.gpu,memory.used,power.draw','--format=csv,noheader'],text=True).strip().split('\n')
    except Exception as e:
        result['gpu_read_error']=str(e)
    parser=argparse.ArgumentParser()
    parser.add_argument('--compact',action='store_true')
    parser.add_argument('--brief',action='store_true')
    args=parser.parse_args()
    if args.brief:
        brief={'utc':result['utc'],'strength_generation_complete':sm['complete_generations'],'strength_configurations_covered':sm['completed_scores'],'strength_fully_judged_configurations':sm['completed_scores']-marker_counts['configurations_with_deferred'],'strength_score_records_covered':marker_counts['records'],'strength_actually_judged_rows':marker_counts['judged'],'strength_deferred_long_rows':marker_counts['deferred'],'strength_configurations_with_deferred':marker_counts['configurations_with_deferred'],'strength_length_defer_policy_active':sm['length_defer_policy_active'],'strength_superseded_scores_preserved':sm['superseded_scores_preserved'],'strength_pending_jobs':(sm['queue'] or {}).get('pending'),'strength_attention':bool(sm['attention']) or bool(sm['quarantined_jobs']),'strength_historical_failures':sm['historical_failure_count'],'strength_quarantined_jobs':len(sm['quarantined_jobs']),'strength_numeric_failures':len(sm['numerical_failure_records']),'capability_complete':cm['complete'],'capability_expected':cm['expected_evaluations'],'capability_active_jobs':len(live.get('active_jobs',[])),'capability_failures':len(live.get('failures',[])),'capability_historical_failures':cm['historical_failure_count'],'capability_quarantined_jobs':len(cm['quarantined_jobs']),'gpus':result.get('gpus',[])}
        print(json.dumps(brief,ensure_ascii=False))
        return
    if args.compact:
        q=sm.get('queue') or {}
        result['strength']={k:v for k,v in sm.items() if k!='queue'}
        result['strength']['queue']={'stage':q.get('stage'),'pending':q.get('pending'),'active':{g:{'id':j['id'],'recent':j.get('recent_output',[])[-3:]} for g,j in q.get('active',{}).items()}}
        result['capability']['progress']={g:{'job':v['job'],'benchmark':v['benchmark'],'done':v['done'],'total':v['total'],'age_seconds':v['age_seconds']} for g,v in cm['progress'].items()}
        s=cm.get('scheduler') or {}
        result['capability']['scheduler']={'source':cm['scheduler_source'],'claimed':s.get('scheduler_claimed',s.get('claimed')),'total_jobs':s.get('total_jobs'),'failure_count':len(s.get('failures',[])),'historical_failure_count':cm['historical_failure_count'],'quarantined_job_count':len(cm['quarantined_jobs']),'active_jobs':len(s.get('active_jobs',[])),'age_seconds':s.get('age_seconds')}
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
