"""Schedule already-planned N test judging on GPU7 after complete generation.

Only advances fixed jobs while the B0 generation still has at least 1200 rows left.
No generation, scoring, selection, or budget settings are changed. The main
orchestrator's process adoption and completion artifacts prevent re-evaluation.
"""
import os,time
from pathlib import Path
from experiment.src.v7_io import read,dump,read_rows
from experiment.src.v7_data import OUT
from experiment.src.run_v7_overrefusal import job,matching_processes,preflight


def main():
    preflight()
    os.environ['V7_ADOPT_RUNNING']='1'
    audit_path=OUT/'audits/early_n_judging.json'
    assert not audit_path.exists(), 'This helper is single-use for the current run'
    audit=dict(status='WAITING_FOR_COMPLETED_GENERATION',reason='Overlap fixed N_42/N_43 safety judging with slower B0/N_44 sealed generation',physical_gpu=7,labels=['N_42','N_43'],completed=[],algorithm_or_budget_changed=False,guard_workers_started_at_once=1,baseline_rows_start_limit=3400)
    dump(audit_path,audit)
    remaining=set(audit['labels'])
    while remaining:
        phase=read(OUT/'execution_status.json')['status']
        b0=OUT/'test/B0/generations.jsonl'
        if phase!='SEALED_TEST_EVALUATION' or b0.exists():
            audit.update(status='RETURNED_REMAINDER_TO_MAIN',remaining=sorted(remaining));dump(audit_path,audit);return
        progress=read(OUT/'progress.json')
        b0_count=next(x['generated'] for x in progress['tests'] if x['label']=='B0')
        if b0_count>3400:
            audit.update(status='RETURNED_REMAINDER_TO_MAIN',remaining=sorted(remaining));dump(audit_path,audit);return
        ready=[]
        for label in sorted(remaining):
            root=OUT/'test'/label
            if (root/'guard_goal_only.jsonl').exists():
                remaining.remove(label);continue
            if (root/'waiting_reference.json').exists() and (root/'generations.jsonl').exists() and not matching_processes(['evaluate','--label',label]):ready.append(label)
        if not ready:
            time.sleep(10);continue
        label=ready[0];root=OUT/'test'/label
        assert len(read_rows(root/'generations.jsonl'))==4600
        # Main judging cannot yet begin: its B0 generation/PPL stage is incomplete.
        assert not b0.exists() and read(OUT/'execution_status.json')['status']=='SEALED_TEST_EVALUATION'
        audit.update(status='JUDGING',current=label,started_unix=time.time(),baseline_generated_at_start=b0_count);dump(audit_path,audit)
        job(['judge_test','--label',label],7,'judge_'+label,root/'guard_goal_only.jsonl')
        audit['completed'].append(label);remaining.remove(label);audit.update(status='WAITING_FOR_COMPLETED_GENERATION',current=None);dump(audit_path,audit)
    audit.update(status='COMPLETE',finished_unix=time.time());dump(audit_path,audit)

if __name__=='__main__':main()
