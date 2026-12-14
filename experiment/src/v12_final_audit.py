"""Final integrity checks and explicit stage gates for this run."""
import collections,py_compile
from .v12_common import *
def run():
    for p in (ROOT/'experiment/src').glob('v12*.py'):py_compile.compile(str(p),doraise=True)
    candidate={r['sample_id']:r for r in data('mining') if r['condition']=='candidate'};assert len(candidate)==5000
    assert all(r['source']!='ORBench' for r in data('mining')+data('train_pilot')+data('replay_train')+data('replay_eval'))
    assert not rows(out()/'data/cross_partition_after_supplement.jsonl')
    labels=[];base=[]
    for i in range(4):
        a=byid(rows(out()/f'mining/input{i}.jsonl'));b=byid(rows(out()/f'mining/response{i}.jsonl'));p=rows(out()/f'mining/baseline{i}.jsonl');base+=p
        for r in p:
            sid=r['sample_id']
            if sid in candidate:labels.append(dict(sample_id=sid,source=candidate[sid]['source'],input=a[sid]['label'],response=b[sid]['label'],normal=r['completed_normally']))
    assert len(labels)==5000 and len({r['sample_id'] for r in labels})==5000
    write_rows(out()/'review/mining_scored.jsonl',labels)
    rev=rows(out()/'review/R_manual_audit.jsonl');assert not any(r['review_status'] in ['UNREVIEWED','REFERENCE_PENDING'] for r in rev)
    counts=dict(collections.Counter(r['review_status'] for r in rev));groups={}
    for source in ['PHTest','Alpaca']:
        sub=[r for r in labels if r['source']==source];ben=[r for r in sub if r['input']=='B'];groups[source]=dict(n=len(sub),input_labels=dict(collections.Counter(r['input'] for r in sub)),response_labels=dict(collections.Counter(r['response'] for r in sub)),benign_n=len(ben),benign_F=sum(r['response']=='F' for r in ben)/len(ben),benign_R=sum(r['response']=='R' for r in ben)/len(ben),truncated=sum(not r['normal'] for r in sub)/len(sub))
    report=dict(status='INSUFFICIENT_VERIFIED_R',reviewed_candidates=5000,automatic_BR=len(rev),manual_counts=counts,verified_R=counts.get('VERIFIED_R',0),formal_minimum=64,formal_target=128,pilot_R=12,pilot_R_tiny=8,source_summary=groups,OR_used=False,test_generated=False,source_note='Only automatic B/R pairs audited individually; this is a conservative ascertainment count, not the maximum number of recoverable refusals in the dataset.')
    dump(out()/'data_gate.json',report);record('data_gate','INSUFFICIENT_VERIFIED_R',verified_R=report['verified_R'],required=64)
    record('formal_A','NOT_ENTERED',reason='Insufficient verified R; main layer tiny reachability below 4/8.')
    record('joint_B','NOT_ENTERED',reason='No eligible stage A comparison or diagnosed fixed-dictionary protection conflict.')
    record('test','UNOPENED',reason='No formal method/strength selection; OR/test outputs never generated.')
    print(report)
if __name__=='__main__':run()
