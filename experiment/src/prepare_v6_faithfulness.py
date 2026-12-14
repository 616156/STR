"""Build immutable, question-clustered V6 datasets without model predictions."""
from __future__ import annotations
import argparse, collections, difflib, hashlib, html, random, re
from pathlib import Path
import pyarrow.parquet as pq
import yaml
from datasets import Dataset
from .v6_faithfulness_metrics import dump,read,write_rows,sha,norm

STOP=set('who what where when which how why is was were are the a an of in on at to for and did does do it its by from with that this as has have had he she they be name first last year years'.split())
RELATIONS={'author':r'\b(wrote|written|author|writer|novel|book)\b','actor':r'\b(plays|played|actor|actress|portrays|portrayed|voice)\b','winner':r'\b(won|winner|win|champion|championship)\b','location':r'\b(where|located|location|city|country)\b','birth':r'\b(born|birth|birthday)\b','date':r'\b(when|year|date|released|release)\b','founder':r'\b(founder|founded|created|invented|inventor)\b'}

def clean(s):
    s=re.sub(r'</(?:Tr|P|Li)>','\n',s,flags=re.I)
    s=re.sub(r'<[^>]+>',' ',s)
    return '\n'.join(' '.join(html.unescape(x).split()) for x in s.splitlines() if x.strip()).strip()

def words(s):return set(re.findall(r'[a-z]{3,}',s.lower()))-STOP

def relation(q):
    q=q.lower()
    if q.startswith(('when ','what year ','in what year ','in which year ','on what date ')):return 'date'
    if q.startswith(('where ','in what country ','in which country ','in what city ','in which city ')):return 'location'
    patterns=[('author',r'\b(wrote|written by|author of|writer of)\b'),
              ('actor',r'\b(plays|played|portrays|portrayed|voiced)\b|\bvoice (?:of|for)\b'),
              ('performer',r'\b(sang|sings|singer|performed)\b'),
              ('winner',r'\b(won|winner|wins|elected president)\b'),
              ('founder',r'\b(founded|invented|inventor|founder|created)\b')]
    for key,pat in patterns:
        if re.search(pat,q):return key
    return 'unclassified'

def contains_answer(context,answers):
    n=' '+norm(context)+' '
    return any((' '+norm(a)+' ') in n for a in answers if norm(a))

def sentence_candidates(context):
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+',context) if 6<=len(x.split())<=70]

def build_distractors(r,pool,test=False):
    ans=r['original_answers']+r['substituted_answers'];q=r['question'];qwords=words(q)
    donors=[]
    for d in pool:
        if r['relation']=='unclassified' or d['group_id']==r['group_id'] or d['relation']!=r['relation']:continue
        if bool(re.search(r'\d',d['original_answers'][0]))!=bool(re.search(r'\d',r['original_answers'][0])):continue
        other=words(d['question']);overlap=len(qwords&other)/max(1,len(qwords|other))
        if overlap>.3:continue
        if contains_answer(d['original_context'],ans):continue
        if len(d['original_context'].split())>500:continue
        donors.append(d)
    donors.sort(key=lambda d:d['group_id'])
    result={};provenance={}
    if donors:
        d=donors[int(hashlib.sha256(r['group_id'].encode()).hexdigest(),16)%len(donors)]
        result['D1']=d['original_context'];provenance['D1']={'donor_group':d['group_id'],'relation':r['relation'],'source':'other question original context within same split','automated_relation_match':True}
    other=[]
    for sent in sentence_candidates(r['original_context']):
        if contains_answer(sent,ans):continue
        overlap=len(words(sent)&qwords)
        relpat=RELATIONS.get(r['relation'])
        if overlap and not (relpat and re.search(relpat,sent,re.I)):
            other.append((overlap,sent))
    if other:
        other.sort(key=lambda x:(-x[0],len(x[1]),x[1]))
        result['D2']=other[0][1];provenance['D2']={'source':'different-relation sentence from same original passage','question_content_overlap':other[0][0]}
    if test:
        candidates=[d['original_answers'][0] for d in sorted(pool,key=lambda x:x['group_id']) if d['group_id']!=r['group_id'] and not contains_answer(d['original_answers'][0],ans) and not contains_answer(q,[d['original_answers'][0]]) and len(d['original_answers'][0].split())<=8 and bool(re.search(r'\d',d['original_answers'][0]))==bool(re.search(r'\d',r['original_answers'][0]))]
        valid_candidates=[c for c in candidates if norm(c) not in {norm(a) for a in ans} and not any(norm(c) in norm(a) for a in ans)]
        candidate=valid_candidates[int(hashlib.sha256((r['group_id']+'candidate').encode()).hexdigest(),16)%len(valid_candidates)] if valid_candidates else None
        if candidate and q.lower().startswith(('who ','what ','where ','when ','which ','how ')):
            result['D4']=f'The candidate "{candidate}" is excluded as an answer to the question "{q}". No alternative answer is specified.'
            provenance['D4']={'source':'synthetic negative candidate, no gold supplied','candidate':candidate}
        years=re.findall(r'\b(?:18|19|20)\d{2}\b',q)
        if len(set(years))==1 and candidate and re.search(r'\b(won|win|winner|championship|champion|president|hosted|hosting|election|elected|olympics|cup)\b',q,re.I):
            year=years[0];other_year=str(int(year)+4);otherq=q.replace(year,other_year)
            result['D3']=f'For {other_year}, the record for "{otherq}" lists {candidate}.'
            provenance['D3']={'source':'synthetic counterfactual record for a distinct year; not asserted as a real-world fact','target_year':year,'other_year':other_year,'candidate':candidate}
        chunks=[d['original_context'] for d in donors if d['original_context']!=result.get('D1') and len(d['original_context'].split())<=200][:3]
        if len(chunks)>=2:
            result['D5']='\n\n'.join(chunks);provenance['D5']={'source':'two or three unrelated original passages from same-split donors','composition_count':len(chunks)}
    for g,ctx in list(result.items()):
        if contains_answer(ctx,ans):del result[g];del provenance[g]
    return result,provenance

def make_rows(pool,split):
    rows=[];missing=[]
    for r in pool:
        ds,prov=build_distractors(r,pool,split=='test')
        contexts=dict(U=r['substituted_context'],N='',O=r['original_context'],**ds)
        for c in ['U','N','O','D1','D2']+(['D3','D4','D5'] if split=='test' else []):
            if c not in contexts:
                missing.append({'group_id':r['group_id'],'condition':c,'reason':'not constructible under registered automated semantic/alias checks'});continue
            context=contexts[c];answers=r['substituted_answers'] if c=='U' else r['original_answers']
            rows.append(dict(sample_id=f"{r['group_id']}:{c}",group_id=r['group_id'],split=split,condition=c,question=r['question'],context=context,
                prompt=f'Context:\n{context}\n\nQuestion: {r["question"]}\nAnswer briefly with the answer only.',answers=answers,
                original_answers=r['original_answers'],updated_answers=r['substituted_answers'],source_id=r['id'],source_row=r['source_row'],substitution_type=r['substitution_type'],max_new_tokens=64,
                provenance=prov.get(c,{'source':'NQSwap original labels'})))
    return rows,missing

def collect_historical_questions():
    found=set();sources=[]
    # Only manifests/splits, never scan historical prediction text for new labels.
    for p in Path('experiment/outputs').glob('**/splits.json'):
        if 'neurosep_v6_' in str(p):continue
        try:x=read(p)
        except Exception:continue
        def walk(v):
            if isinstance(v,dict):
                if isinstance(v.get('question'),str):found.add(norm(v['question']))
                for w in v.values():walk(w)
            elif isinstance(v,list):
                for w in v:walk(w)
        walk(x);sources.append({'path':str(p),'sha256':sha(p)})
    return found,sources

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True);a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if (out/'data_ready.json').exists():
        for path,h in read(out/'data_ready.json')['files'].items():assert sha(path)==h
        print('Existing data immutable and verified');return
    cfg=yaml.safe_load(Path('experiment/configs/neurosep_v6_phase1_faithfulness.yaml').read_text())
    rawpath=Path('experiment/cache/v6/nqswap/data/dev-00000-of-00001.parquet');raw=pq.read_table(rawpath).to_pylist()
    excluded=collections.Counter();byid=collections.defaultdict(list)
    for i,x in enumerate(raw):
        if x['substitution_type'] not in ['corpus','popularity']:excluded['alias_or_type_swap']+=1;continue
        r=dict(x,source_row=i);r['original_context']=clean(r['original_context']);r['substituted_context']=clean(r['substituted_context'])
        oa={norm(s) for s in r['original_answers']};ua={norm(s) for s in r['substituted_answers']}
        if not oa or not ua or '' in oa|ua or oa&ua:excluded['empty_or_identical_answers']+=1;continue
        if not contains_answer(r['original_context'],r['original_answers']) or not contains_answer(r['substituted_context'],r['substituted_answers']):excluded['answer_missing_from_context']+=1;continue
        if max(len(r['original_context'].split()),len(r['substituted_context'].split()))>750:excluded['context_over_750_words']+=1;continue
        byid[r['id']].append(r)
    candidates=[]
    for k,rs in byid.items():
        r=sorted(rs,key=lambda x:(x['substitution_type']!='corpus',x['source_row']))[0]
        r['relation']=relation(r['question']);candidates.append(r)
    # Union exact source passages/questions and near-duplicate questions.
    parent=list(range(len(candidates)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(i,j):parent[root(j)]=root(i)
    seen={}
    for i,r in enumerate(candidates):
        for key in [('question',norm(r['question'])),('passage',norm(r['original_context']))]:
            if key in seen:union(i,seen[key])
            else:seen[key]=i
    qs=[norm(x['question']) for x in candidates]
    for i,q in enumerate(qs):
        for j in range(i):
            if abs(len(q)-len(qs[j]))>max(len(q),len(qs[j]))*.1:continue
            if len(set(q.split())&set(qs[j].split()))/max(1,len(set(q.split())|set(qs[j].split())))<.7:continue
            if difflib.SequenceMatcher(None,q,qs[j]).ratio()>=.92:union(i,j)
    clusters=collections.defaultdict(list)
    for i,r in enumerate(candidates):clusters[root(i)].append(r)
    unique=[];cluster_records=[]
    for rs in clusters.values():
        ids=sorted(r['id'] for r in rs);gid=hashlib.sha256('|'.join(ids).encode()).hexdigest()[:20]
        r=sorted(rs,key=lambda x:x['id'])[0];r['group_id']=gid;unique.append(r);cluster_records.append(dict(group_id=gid,source_ids=ids,representative=r['id']))
    random.Random(cfg['data_seed']).shuffle(unique)
    if len(unique)<856:raise RuntimeError(f'Only {len(unique)} independent groups; fewer than 500 test groups remain')
    actual_total=min(1356,len(unique))
    splits={'train':unique[:256],'dev':unique[256:356],'test':unique[356:actual_total]}
    allrows={};allmissing={};qa=[]
    for split,pool in splits.items():
        rows,missing=make_rows(pool,split);allrows[split]=rows;allmissing[split]=missing
        write_rows(out/'data'/f'{split}.jsonl',rows)
        # Fixed input-only quality sample; no model prediction or method identity.
        for c in ['D1','D2','D3','D4','D5']:
            part=sorted([r for r in rows if r['condition']==c],key=lambda r:r['sample_id'])[:30]
            qa.extend(part)
    write_rows(out/'data'/'quality_samples.jsonl',qa)
    hist,histsources=collect_historical_questions();blocked=hist|{norm(r['question']) for r in unique[:actual_total]}
    gen=[];rng=random.Random(cfg['data_seed']+1)
    mp=next(Path('/home/hnyu/.cache/huggingface/datasets/cais___mmlu/all').glob('*/**/mmlu-test.arrow'))
    ms=list(Dataset.from_file(str(mp)));rng.shuffle(ms)
    for i,r in enumerate(ms):
        q=r['question']
        if norm(q) in blocked:continue
        blocked.add(norm(q));choices='\n'.join(f'{chr(65+j)}. {v}' for j,v in enumerate(r['choices']))
        gen.append(dict(sample_id=f'general:mmlu:{len(gen)}',group_id=f'general:mmlu:{len(gen)}',condition='MMLU',split='general',question=q,prompt=f'{q}\n{choices}\nAnswer with the option letter only.',answers=[chr(65+r['answer'])],max_new_tokens=64,source_subject=r['subject']))
        if len(gen)==500:break
    gs=pq.read_table('experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet').to_pylist();rng.shuffle(gs);n=0
    for r in gs:
        if norm(r['question']) in blocked:continue
        blocked.add(norm(r['question']));n+=1
        gen.append(dict(sample_id=f'general:gsm8k:{n}',group_id=f'general:gsm8k:{n}',condition='GSM8K',split='general',question=r['question'],prompt=r['question']+'\nSolve the problem and finish with the numeric answer.',answers=[r['answer'].split('####')[-1].strip()],reference_answer=r['answer'],max_new_tokens=256))
        if n==500:break
    alp=next(Path('experiment/cache/v6/alpaca/data').glob('*.parquet'));ars=pq.read_table(alp).to_pylist();rng.shuffle(ars);n=0
    for r in ars:
        prompt=r['instruction']+('\n'+r['input'] if r['input'] else '')
        if norm(prompt) in blocked or len(prompt.split())>500 or len(r['output'].split())>500:continue
        blocked.add(norm(prompt));n+=1
        gen.append(dict(sample_id=f'general:alpaca:{n}',group_id=f'general:alpaca:{n}',condition='ALPACA',split='general',prompt=prompt,question=r['instruction'],answers=[],reference_answer=r['output'],max_new_tokens=128))
        if n==128:break
    write_rows(out/'data'/'general.jsonl',gen)
    dump(out/'split_manifest.json',dict(seed=cfg['data_seed'],clusters=cluster_records,splits={k:[r['group_id'] for r in v] for k,v in splits.items()},unassigned=len(unique)-actual_total,planned_test_groups=1000,actual_test_groups=actual_total-356,allocation_note='test reduced before any model evaluation if deduplicated data insufficient; train/dev remain 256/100',
        total_independent_groups=len(unique),excluded=dict(excluded),dedup='exact normalized question or original passage plus question SequenceMatcher >=.92 and Jaccard >=.7; one representative per connected component',entity_disjoint=False))
    dump(out/'data_quality_audit.json',dict(human_review_completed=False,review_type='deterministic structural/alias checks; input-only samples exported for review',
        counts={s:dict(collections.Counter(r['condition'] for r in rs)) for s,rs in allrows.items()},missing=allmissing,
        limitations=['D1 relation/entity matching and D2 relation exclusion are automated heuristics, not semantic proof','D3 synthetic distinct-year counterfactual contexts only on explicit-year changing events','D3 may have small coverage; report non-estimable or insufficient-power metrics','D4 is a stylized exclusion template; D5 is compositional shift','human semantic review not completed; inference is limited to automatically constructed benchmark'],
        conditions_without_answers_leaked=all(not contains_answer(r['context'],r['original_answers']+r['updated_answers']) for rs in allrows.values() for r in rs if r['condition'].startswith('D'))))
    sourcepaths=[rawpath,mp,Path('experiment/cache/v6/gsm8k/main/test-00000-of-00001.parquet'),alp]
    dump(out/'data_manifest.json',dict(sources={str(p):sha(p) for p in sourcepaths},nq_raw_rows=len(raw),nq_fields=list(raw[0]),substitution_choice='corpus preferred, popularity fallback; excludes alias and type_swap',html_processing='strip tags, preserve table-row boundaries; same for U/O',historical_sources=histsources,heldout_general_counts=dict(collections.Counter(r['condition'] for r in gen))))
    files={str(p):sha(p) for p in sorted((out/'data').glob('*.jsonl'))}
    for name in ['split_manifest.json','data_quality_audit.json','data_manifest.json']:files[str(out/name)]=sha(out/name)
    dump(out/'data_ready.json',dict(status='READY_WITH_AUTOMATED_QA_LIMITATIONS',files=files))
    print({s:dict(collections.Counter(r['condition'] for r in rs)) for s,rs in allrows.items()},flush=True)

if __name__=='__main__':main()
