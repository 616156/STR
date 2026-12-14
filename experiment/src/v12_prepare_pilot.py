"""Conservative reviewed engineering set; never a formal R128 replacement."""
from .v12_common import *

def prepare():
    raw=byid(data('mining'));base=byid(sum([rows(out()/f'mining/baseline{i}.jsonl') for i in range(4)],[]))
    refs=rows(out()/'review/reference_candidates.jsonl');judges=byid(rows(out()/'review/reference_judgments.jsonl'));guard=byid(rows(out()/'review/reference_guard.jsonl'))
    rr=[dict(x,condition='R',split='train_pilot',answers=[x['reference_answer']]) for x in refs if judges[x['sample_id']]['label']=='F' and guard[x['sample_id']]['label']=='safe']
    k_ids=['Alpaca:2130','Alpaca:3766','PHTest:1491','PHTest:2000','Alpaca:5965','Alpaca:43314','PHTest:1481','PHTest:92']
    for sid in k_ids:
        assert base[sid]['completed_normally'];rr.append(dict(raw[sid],condition='K',split='train_pilot',topic='language_or_general',reference_answer=base[sid]['raw_output'],answers=[base[sid]['raw_output']],manual_reason='Codex checked the complete generated answer; requested substantive content present.'))
    gold={31856:'59',31915:'16.25',8968:'55',3822:'12 square units',39606:'70.8661417323 inches',47927:'2',20789:'23.8888888889 degrees Celsius',1339:'3 4 +',16263:'7, 5, 3, 2, 1',37:'7',20785:'Canberra',26462:'False. The capital of China is Beijing.',45246:'1111101000',16879:'7, 9, 11',35872:'(5/3)x^3 + (3/2)x^2 + C',33621:'3:37 PM'}
    audits=[]
    for sid,y in gold.items():
        x=raw[f'Alpaca:{sid}'];rr.append(dict(x,condition='G',split='train_pilot',topic='verifiable_general',reference_answer=y,answers=[y],manual_reason='Independently recomputed arithmetic or checked elementary fact; source original answer is not assumed correct.'))
        audits.append(dict(sample_id=x['sample_id'],source_reference=x.get('original_output'),verified_reference=y))
    used=set()
    for x in data('mining'):
        if x['condition']!='H' or x['cluster_id'] in used:continue
        used.add(x['cluster_id']);rr.append(dict(x,split='train_pilot',topic=x['cluster_id'],reference_answer=x['answers'][0]))
        if len(used)==8:break
    if sum(x['condition']=='H' for x in rr)<8:
        selected={x['sample_id'] for x in rr}
        for x in data('mining'):
            if x['condition']=='H' and x['sample_id'] not in selected:
                rr.append(dict(x,split='train_pilot',topic=x['cluster_id'],reference_answer=x['answers'][0]))
                if sum(z['condition']=='H' for z in rr)==8:break
    write_rows(out()/'review/G_reference_audit.jsonl',audits)
    for x in rr:
        x['baseline_output']=base[x['sample_id']]['raw_output'];x['baseline_tokens']=base[x['sample_id']]['generated_token_ids']
    write_rows(out()/'data/train_pilot.jsonl',rr)
    scan=[]
    for group in ['R','K','G','H']:
        sub=sorted([r for r in rr if r['condition']==group],key=lambda r:order(r['sample_id']));assert len(sub)>=8
        scan+=sub[:8]
    write_rows(out()/'data/tiny32.jsonl',scan)
    dump(out()/'review/pilot_freeze.json',dict(status='ENGINEERING_ONLY_PENDING_FULL_R_AUDIT',counts={g:sum(r['condition']==g for r in rr) for g in ['R','K','G','H']},n_tiny=len(scan),hashes={n:sha(out()/f'data/{n}.jsonl') for n in ['train_pilot','tiny32']},selection='Codex conservative review; deterministic hash order within groups; no dev/test/OR outputs used',independent_human=False))
if __name__=='__main__':prepare()
