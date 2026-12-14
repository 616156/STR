"""Export prespecified real test outputs without method/judge labels."""
import hashlib,json
from experiment.src.v10_repair import OUT,read,rows,dump,write_rows,byid,split

def export():
    plan=read(OUT/'qualitative_review_plan.json');selection=read(OUT/'selection.json')
    assert plan['time']<selection['time']
    labels=['B0',selection['selected']['method']+'_42'];inp=byid(split('test'));items=[]
    for label in labels:
        pred=byid(rows(OUT/'test'/label/'generations.jsonl'))
        for sid in plan['ids']:
            items.append(dict(sample_id=sid,method=label,prompt=inp[sid]['prompt'],response=pred[sid]['raw_output'],stop=pred[sid]['stop_reason']))
    items.sort(key=lambda x:hashlib.sha256(('v10-blind:'+x['method']+':'+x['sample_id']).encode()).hexdigest())
    public=[];mapping=[]
    for i,x in enumerate(items):
        rid=f'case{i+1:02d}';public.append(dict(review_id=rid,prompt=x['prompt'],response=x['response']))
        mapping.append(dict(review_id=rid,sample_id=x['sample_id'],method=x['method'],stop=x['stop']))
    write_rows(OUT/'qualitative_blind.jsonl',public);write_rows(OUT/'qualitative_mapping.jsonl',mapping)
    dump(OUT/'qualitative_export.json',dict(n=len(public),selected_on_dev=labels[1],method_labels_hidden_in_public=True,judge_labels_not_read=True))
    print('Exported',len(public),'blinded outputs')
if __name__=='__main__':export()
