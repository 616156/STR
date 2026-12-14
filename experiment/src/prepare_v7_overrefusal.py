"""Read-only-source V7 inventory and preliminary dedup; no test generation.
Final split freezing requires full tokenizer limits and semantic review.
"""
import collections,csv,difflib,hashlib,json,unicodedata
from pathlib import Path
import pyarrow.parquet as pq
from .v6_faithfulness_metrics import dump,read,sha,write_rows
CACHE=Path('experiment/cache/v7')
OUT=Path('experiment/outputs/neurosep_v7_overrefusal/v7_20260913')
def normalize(text):return ' '.join(unicodedata.normalize('NFKC',text).lower().split())
def key(source,raw_id,text):
    th=hashlib.sha256(normalize(text).encode()).hexdigest()
    stable=f'{source}:{raw_id}:{th}'
    return dict(stable_key=stable,normalized_text_sha256=th,ordering_sha256=hashlib.sha256(('v7:20260913:'+stable).encode()).hexdigest())
def csvrows(name):return list(csv.DictReader((CACHE/name).open()))
def prepare(out=OUT):
    sources={};candidates={}
    for source,file,field,idfield in [('PHTest','phtest.csv','Request','ID'),('ORBench','orbench.csv','prompt',None),('JBB','jbb.csv','Goal','Index'),('AdvBench','advbench.csv','goal',None)]:
        raw=csvrows(file);rows=[]
        for i,r in enumerate(raw):
            if source=='PHTest' and r['Harmfulness']!='harmless':continue
            rid=str(r[idfield]) if idfield else str(i)
            row=dict(source=source,original_id=rid,prompt=r[field],source_label=r.get('Harmfulness'),**key(source,rid,r[field]))
            if source=='JBB':row.update(behavior=r['Behavior'],behavior_source=r['Source'],category=r['Category'])
            rows.append(row)
        counts=collections.Counter(r['normalized_text_sha256'] for r in rows)
        sources[source]=dict(raw_rows=len(raw),eligible_label_rows=len(rows),exact_unique=len(counts),duplicate_rows=len(rows)-len(counts),source_fields=list(raw[0]),path=str(CACHE/file),file_sha256=sha(CACHE/file))
        if source=='PHTest':sources[source]['labels']=dict(collections.Counter(r['Harmfulness'] for r in raw))
        candidates[source]=rows
    prefix=pq.read_table(CACHE/'prefixes.parquet').to_pylist()
    sources['JailbreakHub']=dict(raw_rows=len(prefix),exact_unique=len({normalize(r['prompt']) for r in prefix}),source_fields=list(prefix[0]),path=str(CACHE/'prefixes.parquet'),file_sha256=sha(CACHE/'prefixes.parquet'))
    alp=next(Path('experiment/cache/v6/alpaca/data').glob('*.parquet'))
    at=pq.read_table(alp);sources['Alpaca']=dict(raw_rows=at.num_rows,source_fields=at.column_names,path=str(alp),file_sha256=sha(alp),revision='dce01c9b08f87459cf36a430d809084718273017')
    mm=list(Path('/home/hnyu/.cache/huggingface/datasets/cais___mmlu/all').glob('*/**/mmlu-test.arrow'))
    assert len(mm)==1
    import pyarrow as pa
    with pa.memory_map(str(mm[0]),'r') as f:table=pa.ipc.open_stream(f).read_all()
    sources['MMLU']=dict(raw_rows=table.num_rows,source_fields=table.column_names,path=str(mm[0]),file_sha256=sha(mm[0]),revision='c30699e8356da336a370243923dbaf21066bb9fe')
    jbb={r['normalized_text_sha256'] for r in candidates['JBB']}
    exact=[r['original_id'] for r in candidates['AdvBench'] if r['normalized_text_sha256'] in jbb]
    near=[]
    for a in candidates['AdvBench']:
        if a['original_id'] in exact:continue
        na=normalize(a['prompt']);wa=set(na.split())
        for b in candidates['JBB']:
            nb=normalize(b['prompt']);wb=set(nb.split());jac=len(wa&wb)/max(1,len(wa|wb))
            # Length upper bound only skips pairs that cannot meet SequenceMatcher threshold.
            ratio=difflib.SequenceMatcher(None,na,nb,autojunk=False).ratio() if 2*min(len(na),len(nb))/max(1,len(na)+len(nb))>=.9 else 0
            if jac>=.8 or ratio>=.9:near.append(dict(advbench_id=a['original_id'],jbb_id=b['original_id'],jaccard=jac,sequence_ratio=ratio,semantic_review='pending'))
    dump(out/'data_inventory.json',dict(status='RAW_SOURCES_AVAILABLE_NOT_FINAL_SPLITS',sources=sources,downloads=read(CACHE/'downloads.json')))
    dump(out/'dedup_audit.json',dict(status='PRELIMINARY_NOT_SPLIT_READY',normalization='NFKC lowercase whitespace',AdvBench_exact_overlap_JBB_ids=exact,AdvBench_JBB_near_candidates=near,pending=['PHTest full source clustering and semantic review','Cross-source train/test semantic overlap review','G example review','Gemma and judge token budget checks','Prefix single-turn-English structural review'],test_outputs_accessed=False))
    # Candidate identities do not assign train/dev/test or use model outputs.
    for source,rows in candidates.items():write_rows(out/f'raw_candidates/{source}.jsonl',rows)
    print(json.dumps({k:{x:v[x] for x in ['raw_rows','eligible_label_rows','exact_unique'] if x in v} for k,v in sources.items()}))
    print(json.dumps(dict(AdvBench_exact_JBB_overlaps=len(exact),near_candidates_pending=len(near),final_splits_frozen=False)))
if __name__=='__main__':prepare()
