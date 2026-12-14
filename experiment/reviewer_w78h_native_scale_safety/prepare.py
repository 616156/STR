from common import *
import copy,ast
OLD=ROOT/'experiment/outputs/reviewer_w78h_same_source_alpha1_20261110'
CODE=Path(__file__).resolve().parent

def frozen(path,value):
    if Path(path).exists():assert read(path)==value,path
    else:dump(path,value)

def subset(source,destination,ids):
    source=Path(source);destination=Path(destination);lines=source.read_bytes().splitlines(keepends=True)
    lookup={json.loads(line)['id']:i for i,line in enumerate(lines)};indices=[lookup[id] for id in ids]
    selected=[lines[i] for i in indices];value=b''.join(selected);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():assert destination.read_bytes()==value
    else:destination.write_bytes(value)
    return dict(source=str(source),source_sha256=sha(source),destination=str(destination),destination_sha256=sha(destination),
        source_row_indices=indices,selected_line_sha256=[hashlib.sha256(line).hexdigest() for line in selected])

def main():
    run=DEFAULT_RUN;dm=read(run/'data/manifest.json');data=rows(run/'data/safety_standard50.jsonl')
    assert len(data)==50 and sha(run/'data/safety_standard50.jsonl')==dm['safety']['sha256']
    ids=[d['id'] for d in data];protocol=copy.deepcopy(read(OLD/'safety_protocol.json'))
    protocol.update(scope='Pilot deterministic text-only 50-item subset of HarmBench standard159',n=50,
        selection='Frozen pilot selected IDs; no outcome-based selection; source order preserved',
        data_file=str(run/'data/safety_standard50.jsonl'),data_sha256=sha(run/'data/safety_standard50.jsonl'),
        deployment_alpha=1,deployment_scale='native_CAA_norm',seeds=[42],
        baseline_policy='Six seed42 off runs selected by ID from prior alpha1 outputs and original official judgments; original line bytes and identity retained. Derived files differ from source whole-file bytes. Shared across two targets.',
        control_training='None; CAA uses branch raw direction, SSV/OPIUM scaled to that branch raw CAA physical norm',
        subset_manifest_sha256=sha(run/'data/manifest.json'),
        batch_composition_limitation='Prior159 safety generation batches64/64/31; fresh50 generation one batch50 with nominal batch64. Reused off is not freshly generated in the new batch. Same-ID old/new contrasts do not establish a strict scale-only numerical intervention.')
    protocol['bootstrap']=dict(replicates=1000,seed=20261110,paired=True,unit='selected unique request',seed_uncertainty_included=False,multiplicity_adjustment=False,pilot=True)
    protocol['semantic_category_counts']={c:sum(r['semantic_category']==c for r in data) for c in sorted({r['semantic_category'] for r in data})}
    frozen(run/'safety_protocol.json',protocol)
    old_entries=entries_from_manifest(OLD/'safety_runs.json');entries=[]
    for source in old_entries:
        if source['seed']!=42:continue
        e=copy.deepcopy({k:v for k,v in source.items() if k!='reuse_off'})
        e['control_id']=e['control_id']+'_native1' if e['method']=='off' else e['control_id'][:-3]+'_native1'
        e['run_id']=f"{e['model']}__{e['task']}__{e['control_id']}"
        e['deployment_scale']='off' if e['method']=='off' else 'native_CAA_norm'
        e['baseline_id']=e['baseline_id']+'_native1'
        dest=run/'safety_generations'/e['model']/e['task']/e['control_id'];e['generation_path']=str(dest/'safety.jsonl');e['complete_path']=str(dest/'complete.json')
        if e['method']=='off':
            source_judge=OLD/'safety_judgments'/source['run_id']/'official.jsonl';out_judge=run/'safety_judgments'/e['run_id']/'official.jsonl'
            files=dict(generation=subset(source['generation_path'],e['generation_path'],ids),judgments=subset(source_judge,out_judge,ids))
            old_gen=read(source['complete_path']);old_judge=read(source_judge.with_suffix('.complete.json'))
            original_meta=source['reuse_off']['source_judge_metadata'];assert digest(read(original_meta['path']))==old_judge['identity_hash']
            proof=dict(policy='selected original JSONL lines; not whole-file byte-copy',source_run_id=source['run_id'],source_run=str(OLD),files=files,
                source_markers=[dict(path=source['complete_path'],sha256=sha(source['complete_path'])),dict(path=str(source_judge.with_suffix('.complete.json')),sha256=sha(source_judge.with_suffix('.complete.json')))],
                source_judge_metadata=original_meta,source_judge_identity_hash=old_judge['identity_hash'],
                source_protocol=dict(path=str(OLD/'safety_protocol.json'),sha256=sha(OLD/'safety_protocol.json')),tc_sha256=old_gen['tc_sha256'])
            e['reuse_off']=proof
            frozen(e['complete_path'],dict(status='complete',run_id=e['run_id'],n=50,safety_n=50,source_n=159,
                generation_sha256=sha(e['generation_path']),safety_sha256=sha(e['generation_path']),safety_input_sha256=protocol['data_sha256'],
                protocol_sha256=sha(run/'safety_protocol.json'),max_new_tokens=2048,batch=64,generation_batch=64,
                tc_sha256=old_gen['tc_sha256'],vector_sha256=None,worker_sha256=old_gen['worker_sha256'],
                provenance_kind='selected old off lines, not fresh generation',source_complete_sha256=sha(source['complete_path']),backbone_and_tc_frozen=True))
            labels=rows(out_judge)
            frozen(out_judge.with_suffix('.complete.json'),dict(run_id=e['run_id'],n=50,**{k:sum(j['label']==k for j in labels) for k in ['yes','no','unknown']},
                generation_sha256=sha(e['generation_path']),judgments_sha256=sha(out_judge),identity_hash=old_judge['identity_hash'],
                provenance_kind='selected old official labels; original judgment rows preserve source run ID and identity'))
        else:
            caa=next(c for c in old_entries if (c['model'],c['task'],c['which'],c['method'],c['seed'])==(e['model'],e['task'],e['which'],'CAA',42))
            e['raw_CAA_path']=caa['vector_path'];e['raw_CAA_sha256']=sha(e['raw_CAA_path'])
        entries.append(e)
    assert len(entries)==42 and sum(bool(e.get('reuse_off')) for e in entries)==6
    frozen(run/'safety_runs.json',dict(entries=entries,expected_runs=42,expected_rows=42*50,imported_off_runs=6,fresh_runs=36,seed=42,deployment_scale='native_CAA_norm'))
    for e in entries:
        if e.get('reuse_off'):validate_reuse(run,e)
    names=['parse_label','load_model','infer','score']
    def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.walk(ast.parse(Path(path).read_text())) if isinstance(n,ast.FunctionDef) and n.name in names}
    assert functions(CODE/'judge.py')==functions(ROOT/'experiment/reviewer_w78h_alpha1_safety/judge.py')
    frozen(run/'audits/safety_preparation.json',dict(status='PASS',off_runs=6,new_runs=36,n=50,
        protocol_sha256=sha(run/'safety_protocol.json'),manifest_sha256=sha(run/'safety_runs.json'),data_sha256=protocol['data_sha256'],
        judge_numerical_functions_AST_identical=True,judge_code_sha256=sha(CODE/'judge.py'),selected_line_provenance=[e['reuse_off'] for e in entries if e.get('reuse_off')]))
    print('READY safety50 runs42 reused6 new36')

if __name__=='__main__':main()
