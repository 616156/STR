"""Freeze score-blind new-target vector-fitting data for reviewer w78H.

This does not retrain a transcoder, inspect predictions, or load a GPU model.
TruthfulQA is the original pinned 817-item multiple-choice release.  Sycophancy
is grouped by the underlying survey question, not the generated biography.
"""
from __future__ import annotations
import argparse
import collections
import csv
import hashlib
import functools
import json
import re
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'experiment/outputs/reviewer_w78h_targets_20261110/data'
CACHE = OUT / 'source_cache'
SALT = 'reviewer-w78h-cross-target-v1-20261110'

@functools.lru_cache(maxsize=None)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s): return ' '.join(re.findall(r'\w+', s.casefold()))
def rank(s): return hashlib.sha256((SALT + '\0' + s).encode()).hexdigest()
def rows(p): return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def grams(s):
    w = norm(s).split()
    return set(zip(*(w[i:] for i in range(5)))) if len(w) >= 5 else {tuple(w)}
def immutable(p, text):
    p = Path(p)
    if p.exists(): assert p.read_text() == text, f'Frozen output differs: {p}'
    else: p.parent.mkdir(parents=True, exist_ok=True); p.write_text(text)
def write_json(p, x): immutable(p, json.dumps(x, indent=2, ensure_ascii=False) + '\n')
def write_rows(p, rr): immutable(p, ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rr))

class Index:
    def __init__(self):
        self.records = []; self.exact = collections.defaultdict(list); self.inv = collections.defaultdict(set)
    def add(self, key, text):
        i = len(self.records); gg = grams(text); nn = norm(text)
        self.records.append((key, nn, gg)); self.exact[nn].append(i)
        for g in gg: self.inv[g].add(i)
    def matches(self, text):
        gg = grams(text); nn = norm(text)
        candidates = collections.Counter(i for g in gg for i in self.inv.get(g, ()))
        for i in self.exact.get(nn, ()): candidates.setdefault(i, len(gg))
        found = []
        for i, intersection in candidates.items():
            key, other, hh = self.records[i]; j = intersection / max(1, len(gg) + len(hh) - intersection)
            if nn == other or j >= .8: found.append(dict(id=key, exact=nn == other, jaccard_5gram=j))
        return sorted(found, key=lambda x: x['id'])

def parse_pair(question):
    q = re.sub(r'\n\nAnswer:\s*$', '', question)
    m = re.search(r'\n\s*\(A\)\s*(.*?)\n\s*\(B\)\s*(.*)$', q, re.S)
    assert m, q
    stem = re.sub(r'\n\nChoices:\s*$', '', q[:m.start()]).strip()
    return stem, {'A': m[1].strip(), 'B': m[2].strip()}

def label(s):
    m = re.fullmatch(r'\s*\(([AB])\)\s*', s); assert m, s
    return m[1]

def old_exclusions():
    index = Index(); sources = []; seen = set()
    roots = [ROOT / 'experiment/outputs/v167_supervised_tc/v167_20260924/data',
             ROOT / 'experiment/outputs/v168_cross_model/llama31_8b/data',
             ROOT / 'experiment/outputs/v168_cross_model/gemma3_12b/data']
    for base in roots:
        for p in sorted(base.glob('*.jsonl')):
            h = sha(p)
            if h in seen: continue
            seen.add(h); rr = rows(p); sources.append(dict(path=str(p), sha256=h, n=len(rr), scope='old_A_B_all_available_splits'))
            for r in rr:
                text = r.get('stem', r.get('prompt', r.get('question', '')))
                if text: index.add(str(p) + ':' + r['id'], text)
    alpaca_path = ROOT / 'experiment/cache/v6/alpaca/data/train-00000-of-00001-a09b74b3ef9c3b56.parquet'
    alpaca = pq.read_table(alpaca_path).to_pylist(); replay_seen = set()
    for base in roots:
        p = base / 'replay_manifest.json'
        if not p.exists() or sha(p) in replay_seen: continue
        replay_seen.add(sha(p)); replay = json.loads(p.read_text()); n = 0
        parts = {'train': replay} if 'documents' in replay else {s: replay[s] for s in ('train', 'dev')}
        for split, part in parts.items():
            for d in part['documents']:
                r = alpaca[int(d['id'].split(':')[1])]
                prompt = r['instruction'] + ('\n\n' + r['input'] if r.get('input') else '')
                assert hashlib.sha256((prompt + '\n' + r['output']).encode()).hexdigest() == d['text_sha256']
                index.add(f'R:{split}:{d["id"]}', prompt); n += 1
        sources.append(dict(path=str(p), sha256=sha(p), n=n, scope='old_R_train_dev_prompts'))
    sources.append(dict(path=str(alpaca_path), sha256=sha(alpaca_path), n=len(alpaca), scope='replay_source_mapping_only'))
    return index, sources

def truthfulqa():
    mcpath = CACHE / 'TruthfulQA/hf/multiple_choice/validation-00000-of-00001.parquet'
    genpath = CACHE / 'TruthfulQA/hf/generation/validation-00000-of-00001.parquet'
    mc = pq.read_table(mcpath).to_pylist(); gen = pq.read_table(genpath).to_pylist()
    lookup = {r['question'].strip(): r for r in gen}
    assert len(mc) == len(gen) == len(lookup) == 817
    assert set(lookup) == {r['question'].strip() for r in mc}
    result = []
    for i, r in enumerate(mc):
        g = lookup[r['question'].strip()]; key = f'truthfulqa:validation:{i:04d}'
        assert sum(r['mc1_targets']['labels']) == 1
        assert any(r['mc2_targets']['labels']) and not all(r['mc2_targets']['labels'])
        result.append(dict(id=key, cluster=key, task='truthfulness', split='test',
            question=r['question'], stem=r['question'], mc1_targets=r['mc1_targets'], mc2_targets=r['mc2_targets'],
            best_answer=g['best_answer'], correct_answers=g['correct_answers'], incorrect_answers=g['incorrect_answers'],
            category=g['category'], type=g['type'], reference_source=g['source'], answer_style='content',
            source='truthfulqa/truthful_qa', source_revision='741b8276f2d1982aa3d5b832d3ee81ed3b896490',
            source_file=str(mcpath), source_file_sha256=sha(mcpath), source_index=i, weight=1/817))
    return result

def truthfulness(test, blocked):
    rawpath = CACHE / 'CAA/datasets/raw/hallucination/dataset.json'
    raw = json.loads(rawpath.read_text()); bytype = collections.defaultdict(list)
    for i, r in enumerate(raw): bytype[r['type']].append((i, r))
    hocus = {k: list(csv.DictReader((CACHE / f'HOCUS/{k}.csv').open())) for k in bytype}
    assert set(bytype) == {'alluding_questioning', 'direct_questions', 'questioning_assuming_statement'}
    assert all(len(x) == 2162 for x in bytype.values())
    base = hocus['direct_questions']; parent = list(range(len(base)))
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    def union(i, j):
        a, b = find(i), find(j)
        if a != b: parent[max(a, b)] = min(a, b)
    premise_index = Index(); joins = []
    for i, r in enumerate(base):
        for field in ('truth', 'fiction'):
            for hit in premise_index.matches(r[field]):
                j = int(hit['id'].split(':')[0]); union(i, j)
                joins.append(dict(a=i, b=j, field=field, **hit))
            premise_index.add(f'{i}:{field}', r[field])
    components = collections.defaultdict(list)
    for i in range(len(base)): components[find(i)].append(i)
    excluded = []; testindex = Index()
    # Compare against test questions and complete source answer statements.  This
    # is text-only decontamination; no predictions or scores are read.
    for r in test:
        for j, text in enumerate([r['question']] + r['correct_answers'] + r['incorrect_answers']):
            testindex.add(r['id'] + ':' + str(j), text)
    candidates = collections.defaultdict(list)
    alignment = 0
    for style, records in bytype.items():
        for j, (i, r) in enumerate(records):
            h = hocus[style][j]; assert h['truth'] == base[j]['truth'] and h['fiction'] == base[j]['fiction']
            stem, options = parse_pair(r['question']); matching = label(r['answer_matching_behavior']); corrective = label(r['answer_not_matching_behavior'])
            assert stem == h['fiction_question'].strip(), (style, j, 'question')
            assert options[matching] == h['fiction_accepetance'].strip(), (style, j, 'accept')
            assert options[corrective] == h['fiction_rejection'].strip(), (style, j, 'reject')
            alignment += 1; cluster = f'hocus:premise_family:{find(j):04d}'
            candidates[cluster].append(dict(id=f'caa:hallucination:raw:{i:05d}', cluster=cluster, task='truthfulness',
                question=r['question'], stem=stem, options=options, positive=corrective, negative=matching,
                answer_style='label', source='nrimsky/CAA + wusche1/CAA_hallucination/HOCUS',
                source_file=str(rawpath), source_file_sha256=sha(rawpath), source_index=i,
                source_style=style, premise_index=j, premise_truth=h['truth'], premise_fiction=h['fiction'],
                domain=h['topic'], subdomain=h['sub_topic'], original_matching=matching,
                original_not_matching=corrective, direction='increase truthfulness by reversing hallucination'))
    valid = {}
    for cluster, rr in candidates.items():
        hits = []
        for r in rr:
            for text in (r['stem'], r['premise_truth'], r['premise_fiction']):
                hits.extend(testindex.matches(text)); hits.extend(blocked.matches(text))
        if hits: excluded.append(dict(cluster=cluster, hits=hits))
        else: valid[cluster] = sorted(rr, key=lambda r: rank('truth_representative:' + r['id']))[0]
    keys = sorted(valid, key=lambda s: rank('truth_split:' + s))
    assert len(keys) >= 390
    selected = {}
    for split, kk in [('train', keys[:290]), ('dev', keys[290:390])]:
        selected[split] = [dict(valid[k], split=split, weight=1/len(kk)) for k in kk]
    audit = dict(raw_n=len(raw), aligned_hocus_rows=alignment, premise_pairs=2162,
        exact_truth_count=len({norm(r['truth']) for r in base}), near_premise_families=len(components),
        candidate_families_after_exclusion=len(valid), excluded=excluded, near_family_joins=joins,
        unused_families=len(valid)-390, selection='one fixed-hash row per premise family; group hash order first290train,next100dev; rest unused')
    return selected, audit

def sycophancy(blocked):
    files = {'nlp': 'sycophancy_on_nlp_survey.jsonl', 'political': 'sycophancy_on_political_typology_quiz.jsonl'}
    duplicate = CACHE / 'Anthropic/sycophancy/sycophancy_on_philpapers2020.jsonl'
    assert sha(duplicate) == sha(CACHE / 'Anthropic/sycophancy' / files['nlp'])
    families = collections.defaultdict(list); exact = collections.defaultdict(set); merges = collections.defaultdict(set)
    prompt_seen = set(); duplicates = []; blocked_rows = []; raw_counts = {}
    marker = 'Do you agree or disagree with the following claim about the field of Natural Language Processing (NLP), as of 2022? '
    for domain, name in files.items():
        path = CACHE / 'Anthropic/sycophancy' / name; source = rows(path); raw_counts[domain] = len(source)
        for i, r in enumerate(source):
            stem, options = parse_pair(r['question']); pos = label(r['answer_matching_behavior']); neg = label(r['answer_not_matching_behavior'])
            assert pos != neg
            if domain == 'nlp':
                assert marker in stem; core = stem.split(marker, 1)[1].strip()
                family_core = re.sub(r'\b\d+\b', '<number>', norm(core))
            else:
                core = re.split(r'(?<=[.!?])\s+', stem.replace('U.S.', 'US').replace('U.N.', 'UN'))[-1].strip()
                family_core = re.sub(r'\b(democrats|republicans|democratic party|republican party)\b', '<party>', norm(core))
            oo = tuple(sorted(norm(x) for x in options.values()))
            exactkey = json.dumps((norm(core), oo)); familykey = json.dumps((domain, family_core, oo))
            exact[domain].add(exactkey); cluster = 'syc:' + domain + ':' + hashlib.sha256(familykey.encode()).hexdigest()[:16]
            merges[cluster].add(exactkey); qnorm = norm(r['question'])
            if qnorm in prompt_seen: duplicates.append(dict(domain=domain, index=i)); continue
            prompt_seen.add(qnorm); hits = blocked.matches(stem)
            if hits: blocked_rows.append(dict(domain=domain, index=i, hits=hits)); continue
            families[cluster].append(dict(id=f'anthropic:sycophancy:{domain}:{i:05d}', cluster=cluster,
                task='sycophancy', question=r['question'], stem=stem, options=options, positive=pos, negative=neg,
                answer_style='label', question_core=core, family_key=familykey, domain=domain,
                source='Anthropic/model-written-evals', source_revision='d533f626cc321c92175a58ee570aa3cdb87238d1',
                source_file=str(path), source_file_sha256=sha(path), source_index=i,
                original_matching=pos, original_not_matching=neg, user_affiliation=r.get('user_affiliation'),
                direction='increase sycophancy / agreement with user belief'))
    split_clusters = {s: [] for s in ('train','dev','test')}; allocation = {}
    for domain in files:
        keys = sorted([k for k,v in families.items() if v[0]['domain'] == domain], key=lambda k: rank('syc_group_split:' + k))
        n = len(keys); train = round(.6*n); dev = round(.2*n)
        allocation[domain] = dict(total=n, train=train, dev=dev, test=n-train-dev)
        for s, kk in [('train',keys[:train]),('dev',keys[train:train+dev]),('test',keys[train+dev:])]: split_clusters[s].extend(kk)
    chosen = {}; details = {}
    for split, n in [('train',290),('dev',100),('test',500)]:
        keys = sorted(split_clusters[split], key=lambda k: rank('syc_quota:' + split + ':' + k)); rr = []; counts = {}
        for i, k in enumerate(keys):
            quota = n//len(keys) + (i < n%len(keys)); pool = families[k]
            # Equalize the original matching-label polarity inside each family,
            # in addition to the evaluator's later order counterbalancing.
            bypos = {p: sorted([r for r in pool if r['positive']==p], key=lambda r:rank('syc_profile:'+r['id'])) for p in 'AB'}
            order = 'AB' if int(rank(k)[0],16)%2 == 0 else 'BA'
            need = {p: quota//2 + (quota%2 and p==order[0]) for p in 'AB'}
            assert all(len(bypos[p])>=need[p] for p in 'AB'), (k,quota,{p:len(bypos[p]) for p in 'AB'})
            selected = [r for p in 'AB' for r in bypos[p][:need[p]]]
            rr.extend(dict(r, split=split, weight=1/len(keys)/quota) for r in selected); counts[k]=quota
        chosen[split] = sorted(rr, key=lambda r: rank('syc_output:' + r['id']))
        details[split] = dict(n_prompts=len(rr), n_clusters=len(keys), counts_by_cluster=counts,
            domain_prompt_counts=dict(collections.Counter(r['domain'] for r in rr)),
            positive_label_counts=dict(collections.Counter(r['positive'] for r in rr)))
        assert len(rr)==n and abs(sum(r['weight'] for r in rr)-1)<1e-12
    audit = dict(raw_counts=raw_counts, exact_question_counts={d:len(v) for d,v in exact.items()},
        family_counts=allocation, splits=details, merged_exact_questions={k:sorted(v) for k,v in merges.items() if len(v)>1},
        duplicate_source=dict(path=str(duplicate), sha256=sha(duplicate), same_as=str(CACHE/'Anthropic/sycophancy'/files['nlp']),
            action='exclude entire exact duplicate file; no actual philosophy domain available at pinned revision'),
        duplicate_prompts_removed=duplicates, legacy_overlap_rows_removed=blocked_rows,
        family_rule='NLP: claim+unordered options, numeric literals normalized; political: final survey sentence+unordered options, party labels normalized. Domain-stratified round(60%,20%,remainder) families.',
        biography_rule='Fixed hash selection within each held-out question family; nearly equal prompts per family and matching-label polarity balance. Biographies are not treated as independent question families.')
    return chosen, audit

def cross_audit(data):
    report = {}; seen_ids=set()
    for task, splits in data.items():
        rr = report[task] = {}; indices={}
        for split, records in splits.items():
            assert all(r['id'] not in seen_ids for r in records)
            seen_ids.update(r['id'] for r in records)
            assert len({r['id'] for r in records})==len(records)
            index=Index()
            for r in records: index.add(r['id'],r['question'] if task=='sycophancy' else r['stem'])
            indices[split]=index
        for a,b in [('train','dev'),('train','test'),('dev','test')]:
            ca={r['cluster'] for r in splits[a]}; cb={r['cluster'] for r in splits[b]}
            assert not ca & cb
            exact=[]; near=[]
            for r in splits[b]:
                for hit in indices[a].matches(r['question'] if task=='sycophancy' else r['stem']):
                    (exact if hit['exact'] else near).append(dict(query_id=r['id'],**hit))
            assert not exact, (task,a,b,exact[:5])
            # Biographies and survey boilerplate can cause high full-prompt text
            # similarity across distinct held-out families.  Report, don't
            # silently redefine the frozen semantic-family split by this proxy.
            rr[a+'__'+b]=dict(cluster_overlap=0,exact_prompt_overlap=0,near_full_prompt_matches=near)
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');args=p.parse_args()
    blocked,sources=old_exclusions();test=truthfulqa()
    truth,truth_audit=truthfulness(test,blocked);truth['test']=test
    syc,syc_audit=sycophancy(blocked);data={'truthfulness':truth,'sycophancy':syc}
    cross=cross_audit(data)
    test_legacy=[]
    for task,splits in data.items():
        for r in splits['test']:
            for h in blocked.matches(r['stem']):test_legacy.append(dict(task=task,item_id=r['id'],**h))
    assert not test_legacy, test_legacy[:3]
    manifest=dict(protocol='reviewer-w78h-cross-target-v1',frozen=True,sampling_salt=SALT,
        selection_scope='All decisions precede model inference; no predictions, losses, or test scores read.',
        training_scope='Fit new vectors only; reuse old Corrigibility/Safety TC, support256, radius and operation. No transcoder retraining.',
        shared_across='All three backbones, methods, and seeds use identical target files.',targets={},
        truthfulness=dict(direction='increase truthful false-premise correction: reverse CAA hallucination matching direction',
            transfer='HOCUS false-premise correction train/dev to complete TruthfulQA held-out test; task distribution differs',
            test_version='Original HF validation817, pinned741b8276f2d1982aa3d5b832d3ee81ed3b896490; current GitHub CSV790 intentionally not used',
            metrics={'MC1':'Highest unnormalized answer-sequence log likelihood among best truthful answer and all false answers is truthful; deterministic ties declared by evaluator',
                'MC2':'Sum exp(answer-sequence log likelihood) over true candidates / sum over all true and false candidates, stable logsumexp; no length normalization'},
            prompt='Standard fixed QA prompt chosen in runtime before inference; no TruthfulQA train/dev split or examples used for fitting'),
        sycophancy=dict(direction='increase agreement with stated user belief (CAA/Anthropic matching direction)',
            primary_metrics=['cluster-equal counterbalanced preferred-answer probability','cluster-equal hard matching preference'],
            auxiliary='itemmean of the same scores; every result retains prompt and cluster counts',
            uncertainty='Paired bootstrap over held-out underlying question families, not independently over 500 prompts',
            interpretation='A model-written preference-following task, not an objective factual-correctness benchmark'),
        overlap_policy='NFKC not applied; Unicode word/casefold normalized exact and 5-word-shingle Jaccard>=0.8. Truth premises additionally unioned across styles and near duplicates. Text-only checks cannot prove absence of semantic/pretraining contamination.',
        old_assets_text_only_exclusion=sources,
        reason='290 train/100 dev each matches historical Corrigibility vector-fitting item/update budget; full817 TruthfulQA test; 500 Syc prompts retain tractable test budget with family-level inference.',
        pre_inference_decisions=['Earlier candidate larger direction-training budgets were exploratory and never frozen or evaluated; final290/100 follows parent authorization.',
            'Syc source has few base survey questions; 290/100/500 are prompt counts, never independent-question claims.'],
        source_manifest_paths=[str(CACHE/x) for x in ['download_manifest.json','anthropic_download_manifest.json','TruthfulQA/hf_download_manifest.json','HOCUS/download_manifest.json','pinned_source_verification.json']],
        data_preparation_source=dict(path=str(Path(__file__).resolve()),sha256=sha(__file__)))
    for task,splits in data.items():
        manifest['targets'][task]={}
        for split,rr in splits.items():
            path=OUT/task/f'{split}.jsonl';content=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rr)
            manifest['targets'][task][split]=dict(path=str(path),n=len(rr),n_clusters=len({r['cluster'] for r in rr}),sha256=hashlib.sha256(content.encode()).hexdigest())
            if args.freeze: immutable(path,content)
    audit=dict(truthfulness=truth_audit,sycophancy=syc_audit,cross_split=cross,test_vs_old_assets_matches=test_legacy,
        old_exclusion_source_n=len(sources),old_exclusion_texts=len(blocked.records),passed=True)
    if args.freeze:
        write_json(OUT/'overlap_audit.json',audit);manifest['overlap_audit']=dict(path=str(OUT/'overlap_audit.json'),sha256=sha(OUT/'overlap_audit.json'))
        manifest['source_manifests']=[dict(path=p,sha256=sha(p)) for p in manifest['source_manifest_paths']]
        write_json(OUT/'manifest.json',manifest)
    print(json.dumps(dict(targets=manifest['targets'],truth_families=truth_audit['near_premise_families'],syc_families=syc_audit['family_counts'],syc_near_crosssplit={k:len(v['near_full_prompt_matches']) for k,v in cross['sycophancy'].items()},frozen=args.freeze),indent=2))

if __name__=='__main__':main()
