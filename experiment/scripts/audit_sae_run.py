"""Recompute SAE metrics independently from saved raw generations and check artifacts."""
import argparse,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.sae_metrics import score,paired
from src.rank_sae_features import dump

p=argparse.ArgumentParser();p.add_argument('run_dir');a=p.parse_args();out=Path(a.run_dir)
cfg=json.loads((out/'config_resolved.json').read_text())['config']
rows=[json.loads(l) for l in (out/'generations.jsonl').read_text().splitlines()]
cache={}; groups={}
for r in rows:
    k=(r['split'],r['method'],r['sample_id']);assert k not in cache,k;cache[k]=r
    groups.setdefault(k[:2],[]).append(r)
    assert all(r[k]==v for k,v in score(r.get('answer_text',r['raw_output']),r['gold_answer'],r['truncated']).items())
    if r.get('protocol_version'):
        assert r['raw_output']==r['raw_generated_text']
        marker=cfg['stop']['literal']
        if r['stop_reason']=='marker':assert r['answer_text']==r['raw_generated_text'].split(marker,1)[0]
        assert r['truncated']==(r['stop_reason']=='max_new_tokens')
        if r.get('feature') is not None:
            expected_count=1 if r['position']=='prompt_only' else r['generated_token_count']
            assert r['effective_intervention_count']==expected_count
    for event in r['intervention_events']:
        assert event['stop']>event['start']
        if event['kind']=='prefill':assert event['start']==r['padded_prompt_length']-1
        else:assert r['position']=='prompt_and_generation'
        assert event['delta_norm_mean']>=0
for r in json.loads((out/'effects.json').read_text()):
    split=r['split'];m=r['method']
    if split in ['test','ood'] and 'feature' in r:m=f"f{r['feature']}_a{r['alpha']:g}_{r['position']}_{r['mode']}"
    new=groups[(split,m)]
    base_method='strong_prompt' if r.get('mode')=='ablate' else 'baseline'
    base=[cache[(split,base_method,x['sample_id'])] for x in new]
    expected=paired(base,new)
    for k,v in expected.items():
        if v is None:assert r[k] is None
        else:assert abs(r[k]-v)<1e-9,(r,k,v)
selection=json.loads((out/'selected_configs.json').read_text())
assert selection['frozen_before_test']
assert json.loads((out/'weights_before.json').read_text())['sha256']==json.loads((out/'weights_after.json').read_text())['sha256']
assert json.loads((out/'finite_difference.json').read_text())['passed']
assert json.loads((out/'completion.json').read_text())['status']=='completed'
required=['effects.csv','report.md','gain_flip_scatter.svg','strength_curves.svg','confidence_intervals.json','showcase.json','candidates.jsonl']
for name in required:assert (out/name).stat().st_size>0
import xml.etree.ElementTree as ET
for name in ['gain_flip_scatter.svg','strength_curves.svg']:ET.parse(out/name)
source_paths=[*Path('experiment/src').glob('*.py'),*Path('experiment/scripts').glob('*.py'),Path(cfg['_config_path'])]
manifest={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
dump(out/'source_manifest.json',manifest)
result={'passed':True,'raw_generation_count':len(rows),'unique_generated_configurations':len(groups),
        'counts_by_split':{s:sum(r['split']==s for r in rows) for s in ['discovery','validation','test','ood']},
        'raw_outputs_rescore_identical':True,'effect_matrix_recalculation_identical':True,'svg_xml_valid':True,
        'weights_unchanged':True,'candidate_count':len((out/'candidates.jsonl').read_text().splitlines()),
        'selection_status':selection['status']}
dump(out/'final_audit.json',result);print(json.dumps(result,indent=2))
