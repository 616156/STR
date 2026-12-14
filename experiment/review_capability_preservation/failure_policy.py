"""Conservative background recovery policy; no changes to scientific inference settings."""
from cap_common import *
import re

KNOWN_SDPA='Expected mha_graph.execute(handle, variant_pack, workspace_ptr.get()).is_good() to be true, but got false'

def classify_failure(text):
    if 'Traceback (most recent call last):' not in text:
        return 'unknown_or_external_exit'
    trace=text.rsplit('Traceback (most recent call last):',1)[1]
    last=next((line.strip() for line in reversed(trace.split('\n')) if line.strip()),'')
    if any(s in trace for s in ['NaN generation logits','positive infinity generation logits','no finite generation logits']):
        return 'numerical_failure'
    if 'OutOfMemoryError' in trace or 'CUDA out of memory' in trace:
        return 'cuda_oom_not_automatically_retried'
    if last.startswith('RuntimeError: '+KNOWN_SDPA) and ('sdpa_attention.py' in trace or 'scaled_dot_product_attention' in trace):
        return 'known_sdpa_execution_error'
    return 'unknown_exception'

def read_failure_window(path,offset=0):
    if not path or not Path(path).is_file():return ''
    with Path(path).open('rb') as f:
        f.seek(0,2);end=f.tell();f.seek(max(offset,end-2*1024*1024));return f.read().decode('utf-8',errors='replace')

def recovery_decision(classification,scheduled_retries):
    return 'retry_same_frozen_job_once' if classification=='known_sdpa_execution_error' and scheduled_retries<1 else 'quarantine_job_continue_others'

def output_snapshot(scope):
    result=[]
    for name in scope:
        d=Path(name);p=d/'predictions.jsonl';c=d/'complete.json'
        if not p.exists() and not c.exists():continue
        row={'directory':str(d),'complete':c.exists()}
        if p.exists():
            row.update(predictions_sha256=sha(p),bytes=p.stat().st_size,physical_rows=sum(1 for _ in p.open('rb')))
        if c.exists():
            saved=read(c);row['completion_sha256']=sha(c);row['n']=saved['n']
            row['completion_prediction_hash_matches']=saved['predictions_sha256']==row.get('predictions_sha256')
            if not row['completion_prediction_hash_matches']:raise RuntimeError('Completed prediction hash mismatch: '+str(p))
        result.append(row)
    return result

def validate_preserved_outputs(snapshot):
    checks=[]
    for old in snapshot:
        p=Path(old['directory'])/'predictions.jsonl'
        if not p.exists():raise RuntimeError('Recovery lost prediction file: '+str(p))
        if old['complete']:
            preserved=sha(p)==old['predictions_sha256']
        else:
            with p.open('rb') as f:preserved=hashlib.sha256(f.read(old['bytes'])).hexdigest()==old['predictions_sha256']
        checks.append({'directory':old['directory'],'prefix_or_completed_hash_preserved':preserved})
    return checks
