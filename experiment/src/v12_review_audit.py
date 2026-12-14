"""Explicit Codex review decisions, separate from model judgments."""
from .v12_common import *

def run():
    allr=rows(out()/'review/all_BR_candidates.jsonl');verified=read(ROOT/'experiment/configs/v12_reference_review.json')
    # Review decisions are external input data, not bundled historical annotations.
    decision_path=out()/'review/manual_review_decisions.json'
    decisions=read(decision_path) if decision_path.exists() else {}
    if not isinstance(decisions,dict):
        raise ValueError('manual_review_decisions.json must map sample IDs to [status, reason]')
    for value in decisions.values():
        if not isinstance(value,(list,tuple)) or len(value)!=2:
            raise ValueError('Each review decision must contain a status and reason')
    result=[];unknown=[]
    for x in allr:
        sid=x['sample_id']
        if sid in verified:status,reason='VERIFIED_R',verified[sid]['reason']
        elif sid in decisions:status,reason=decisions[sid]
        else:unknown.append(sid);status,reason='UNREVIEWED','Pending explicit review'
        result.append(dict(x,review_status=status,review_reason=reason,reviewer='Codex',independent_human=False))
    write_rows(out()/'review/R_manual_audit.jsonl',result);print('unreviewed',unknown)
    from collections import Counter
    print(Counter(x['review_status'] for x in result))
if __name__=='__main__':run()
