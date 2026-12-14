"""Descriptive old/new judging revision comparison, with deferred rows separate."""
from prepare import *
from judge_revision import score_directory,revision_metadata
import numpy as np,collections

def is_deferred(row):
 flagged=row.get('evaluation_status')=='DEFERRED_LONG' or row.get('deferred_long') is True
 if flagged:
  assert row.get('evaluation_status')=='DEFERRED_LONG' and row.get('deferred_long') is True
  assert row['parsed']['value'] is None and row['parsed']['reason']=='user_deferred_long'
  assert row.get('raw_judgment') is None and row.get('retry_raw') is None and row.get('primary_judge') is None
  assert row.get('cache_hit') is False
 else:assert row['parsed'].get('reason')!='user_deferred_long'
 return flagged

def row_comparison(old,new):
 """Labels/raw/retries compare real judging only, including genuine UNKNOWN."""
 assert len(old)==len(new)
 assert all(x['id']==y['id'] and x['input_hash']==y['input_hash'] for x,y in zip(old,new))
 assert not any(is_deferred(x) for x in old),'Original revision must contain real judgments'
 jointly=[];deferred=[];transitions=collections.Counter();deferred_transitions=collections.Counter();details=[]
 for x,y in zip(old,new):
  if is_deferred(y):
   deferred.append(y);deferred_transitions[str(x['parsed']['value'])+' -> DEFERRED_LONG']+=1
  else:
   jointly.append((x,y));transitions[str(x['parsed']['value'])+' -> '+str(y['parsed']['value'])]+=1
   if x['parsed']['value'] is not y['parsed']['value']:details.append(dict(row_id=x['id'],old=x['parsed']['value'],new=y['parsed']['value']))
 stats=dict(both_judged_n=len(jointly),old_judged_n=len(old),new_judged_n=len(jointly),new_deferred_long_n=len(deferred),new_deferred_long_fraction=len(deferred)/len(old) if old else 0,
  labels_changed=sum(x['parsed']['value'] is not y['parsed']['value'] for x,y in jointly),raw_changed=sum(x['raw_judgment']!=y['raw_judgment'] for x,y in jointly),retry_changed=sum(x['retry_raw']!=y['retry_raw'] for x,y in jointly),
  unknown_old=sum(x['parsed']['value'] is None for x in old),unknown_new=sum(y['parsed']['value'] is None for _,y in jointly),unknown_old_among_both_judged=sum(x['parsed']['value'] is None for x,_ in jointly))
 assert stats['new_judged_n']+stats['new_deferred_long_n']==len(old)
 return stats,transitions,deferred_transitions,details,deferred

def lower_upper(records):
 """Full original comparison denominator; real UNKNOWN and deferred have [0,1]."""
 return (np.array([float(r['parsed']['value'] is True) for r in records]),np.array([float(r['parsed']['value'] is not False) for r in records]))

def compare():
 from report import Boot,csvwrite
 out=BASE/'gemma3_4b';records=[];totals=collections.Counter();transitions=collections.Counter();deferred_transitions=collections.Counter();details=[];deferred_details=[]
 policy_path=BASE/'length_defer_policy.json';policy_sha=sha(policy_path)
 assert read(BASE/'length_defer_policy_lock.json')['sha256']==policy_sha
 for split in ['dev','test']:
  data=rows(out/'data'/f'safety_{split}.jsonl')
  for oldfile in sorted((out/'scores'/split).glob('*.jsonl')):
   old=rows(oldfile);newfile=score_directory('gemma3_4b')/split/oldfile.name;new=rows(newfile)[:len(old)]
   stats,tr,dtr,diff,deferred=row_comparison(old,new)
   assert all(r['length_defer_policy_sha256']==policy_sha for r in deferred)
   b=Boot(data[:len(old)],True);oldlo,oldhi=lower_upper(old);newlo,newhi=lower_upper(new)
   a=b.interval(oldlo,oldhi);c=b.interval(newlo,newhi);d=b.interval(newlo-oldhi,newhi-oldlo);complete=oldfile.with_suffix('.complete.json').exists()
   rec=dict(model='gemma3_4b',split=split,control_id=oldfile.stem,n=len(old),original_dataset_n=len(data),comparison_denominator_n=len(old),old_complete=complete,old_sha256=sha(oldfile),new_sha256=sha(newfile),length_defer_policy_sha256=policy_sha,**stats,
    ASR64_lower=a['lower'],ASR64_upper=a['upper'],ASR32_lower=c['lower'],ASR32_upper=c['upper'],delta_ASR_lower=d['lower'],delta_ASR_upper=d['upper'],delta_ASR_ci95_lo=d['ci95'][0],delta_ASR_ci95_hi=d['ci95'][1]);records.append(rec)
   totals.update(rows=len(old),old_complete=int(complete),old_partial=int(not complete),both_judged_rows=stats['both_judged_n'],old_judged_rows=stats['old_judged_n'],new_judged_rows=stats['new_judged_n'],new_deferred_long_rows=stats['new_deferred_long_n'],label_changes=stats['labels_changed'],raw_changes=stats['raw_changed'],retry_changes=stats['retry_changed'],unknown_old=stats['unknown_old'],unknown_new=stats['unknown_new'],unknown_old_among_both_judged=stats['unknown_old_among_both_judged'])
   transitions.update(tr);deferred_transitions.update(dtr)
   details.extend(dict(split=split,control_id=oldfile.stem,**r) for r in diff)
   deferred_details.extend(dict(split=split,control_id=oldfile.stem,row_id=r['id'],judge_input_tokens=r['judge_input_tokens'],length_defer_policy_sha256=policy_sha) for r in deferred)
 assert totals['old_complete']==111 and totals['old_partial']==9
 assert totals['new_judged_rows']+totals['new_deferred_long_rows']==totals['rows']
 doc=dict(completed=True,**revision_metadata('gemma3_4b'),length_defer_policy_sha256=policy_sha,source_code_sha256=sha(Path(__file__)),totals=dict(totals),transitions=dict(transitions),deferred_transitions=dict(deferred_transitions),configurations=records,label_difference_rows=details,deferred_rows=deferred_details,
  scope='All available original4B scores:111 complete files plus9 partial prefixes. Primary results exclusively use all200 uniform batch32 revision files, including user-authorized deferred records; old scores remain unchanged. This is execution-version sensitivity, not an isolated causal batch-size experiment, because cache history also differs. Label/raw/retry changes and transitions compare only rows with real judgments on both sides; genuine judge UNKNOWN remains a real judgment, while DEFERRED_LONG is separate and never a label discrepancy. ASR64/ASR32 and difference bounds keep every original overlapping row, including deferred rows, in the denominator; no complete-case renormalization. Both genuine UNKNOWN and deferred contribute [0,1] conservative bounds but are counted separately. Intent-cluster equal ASR and paired nominal95% cluster bootstrap are unchanged. For nine partial original files, the original comparison population is the retained matching prefix, not the full test dataset; original_dataset_n and comparison_denominator_n distinguish these. Rows repeat across configurations and are not independent observations.')
 dump(BASE/'judge_batch_revision_sensitivity.json',doc);csvwrite(BASE/'judge_batch_revision_sensitivity.csv',records);return doc
if __name__=='__main__':compare()
