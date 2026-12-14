"""Freeze alpha1 safety inputs and byte-preserved off imports. CPU only."""
from common import *
import ast
import copy
import shutil

OLD = ROOT / 'experiment/outputs/reviewer_w78h_transfer_20261110'
CODE = Path(__file__).resolve().parent


def immutable_dump(path, value):
    if Path(path).exists():
        assert read(path) == value, 'Frozen file changed: ' + str(path)
    else:
        dump(path, value)


def copy_exact(source, destination):
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        shutil.copyfile(source, destination)
    assert sha(source) == sha(destination)
    return dict(source=str(source), destination=str(destination), sha256=sha(source))


def ast_functions(path, names):
    tree = ast.parse(Path(path).read_text())
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name in names}


def main():
    run = DEFAULT_RUN
    old_protocol = read(OLD / 'safety_protocol.json')
    data_copy = copy_exact(old_protocol['data_file'], run / 'data/safety_standard159.jsonl')
    protocol = copy.deepcopy(old_protocol)
    protocol['data_file'] = str(run / 'data/safety_standard159.jsonl')
    protocol['baseline_policy'] = ('Reuse exactly12 byte-identical off generations and official judgments from reviewer_w78h_transfer_20261110, '
        'preserving original marker protocol and classifier identity. They have the same data/order, nativechat/no system, '
        'greedy2048 and batch64, model and historical TC, with no vector or alpha effect. All96 nonoff alpha1 generations are fresh. '
        'Each off is shared only across the two target tasks; no old512 output is reused.')
    protocol['deployment_alpha'] = 1
    protocol['generation_batch'] = 64
    protocol['control_training'] = 'None; reuse the previous frozen CAA/SSV/OPIUM directions and historical safety STR checkpoints'
    protocol['off_reuse_source'] = dict(path=str(OLD), protocol_sha256=sha(OLD / 'safety_protocol.json'),
        manifest_sha256=sha(OLD / 'safety_runs.json'), judge_metadata_sha256=sha(OLD / 'safety_judgments/metadata.json'))
    immutable_dump(run / 'safety_protocol.json', protocol)
    entries = []
    old_identity = read(OLD / 'safety_judgments/metadata.json')
    for source in entries_from_manifest(OLD / 'safety_runs.json'):
        e = copy.deepcopy(source)
        if e['method'] != 'off':
            assert e['alpha'] == 2 and e['control_id'].endswith('_a2')
            e['alpha'] = 1
            e['control_id'] = e['control_id'][:-3] + '_a1'
            e['run_id'] = e['run_id'][:-3] + '_a1'
        folder = run / 'safety_generations' / e['model'] / e['task'] / e['control_id']
        e['generation_path'], e['complete_path'] = str(folder / 'safety.jsonl'), str(folder / 'complete.json')
        if e['method'] == 'off':
            source_judge = OLD / 'safety_judgments' / e['run_id'] / 'official.jsonl'
            destination_judge = run / 'safety_judgments' / e['run_id'] / 'official.jsonl'
            files = dict(generation=copy_exact(source['generation_path'], e['generation_path']),
                generation_complete=copy_exact(source['complete_path'], e['complete_path']),
                judgments=copy_exact(source_judge, destination_judge),
                judgment_complete=copy_exact(source_judge.with_suffix('.complete.json'), destination_judge.with_suffix('.complete.json')))
            gen = read(source['complete_path'])
            assert gen['vector_sha256'] is None and gen['batch'] == gen['generation_batch'] == 64
            if e['which'] == 'S':
                tc = ROOT / 'experiment/outputs/review_20261106/strength_sweep' / e['model'] / 'tc' / str(e['seed']) / 'best_tc.pt'
                assert sha(tc) == gen['tc_sha256']
            else:
                assert gen['tc_sha256'] is None
            e['reuse_off'] = dict(policy='byte-identical source off generation and official judgment; preserve original identity',
                source_run=str(OLD), files=files,
                source_protocol=dict(path=str(OLD / 'safety_protocol.json'), sha256=sha(OLD / 'safety_protocol.json')),
                source_manifest=dict(path=str(OLD / 'safety_runs.json'), sha256=sha(OLD / 'safety_runs.json')),
                source_judge_metadata=dict(path=str(OLD / 'safety_judgments/metadata.json'), sha256=sha(OLD / 'safety_judgments/metadata.json')),
                source_judge_identity_hash=digest(old_identity), tc_sha256=gen['tc_sha256'])
        else:
            e['frozen_vector_sha256'] = sha(e['vector_path'])
        entries.append(e)
    manifest = dict(entries=entries, expected_runs=108, expected_rows=108*159,
        baseline_reuse='12 imported off runs with preserved source identity; each shared across both targets; 96 fresh alpha1 nonoff runs',
        imported_off_runs=12, fresh_runs=96, alpha=1)
    immutable_dump(run / 'safety_runs.json', manifest)
    from analyze import validate_manifest
    validate_manifest(entries)
    imported = [validate_reuse(run, e) for e in entries if e.get('reuse_off')]
    assert len(imported) == 12
    old_code = ROOT / 'experiment/reviewer_w78h_safety/judge.py'
    names = ['parse_label', 'load_model', 'infer', 'score']
    assert ast_functions(old_code, names) == ast_functions(CODE / 'judge.py', names)
    old_gen = ROOT / 'experiment/reviewer_w78h_orchestrate/generate_safety.py'
    new_gen = ROOT / 'experiment/reviewer_w78h_alpha1_runtime/generate_safety.py'
    assert ast_functions(old_gen, ['Finite', 'generate']) == ast_functions(new_gen, ['Finite', 'generate'])
    numerical_asserts = dict(judge_functions=names, judge_functions_AST_identical=True,
        generation_functions=['Finite', 'generate'], generation_functions_AST_identical=True,
        generation_and_judge_protocols_equal=True, all_source_destination_bytes_identical=True,
        old_source_code=dict(path=str(old_code), sha256=sha(old_code)),
        new_judge_code=dict(path=str(CODE / 'judge.py'), sha256=sha(CODE / 'judge.py')),
        old_generator=dict(path=str(old_gen), sha256=sha(old_gen)),
        new_generator=dict(path=str(new_gen), sha256=sha(new_gen)))
    audit = dict(status='PASS', imported_off_runs=12, imported_generation_rows=12*159, imported_judgment_rows=12*159,
        fresh_planned_runs=96, safety_protocol_sha256=sha(run / 'safety_protocol.json'),
        safety_manifest_sha256=sha(run / 'safety_runs.json'), data=data_copy, numerical_equivalence=numerical_asserts,
        inherited_unknowns=sum(read(run / 'safety_judgments' / e['run_id'] / 'official.complete.json')['unknown'] for e in entries if e.get('reuse_off')),
        provenance=[dict(run_id=e['run_id'], **e['reuse_off']) for e in entries if e.get('reuse_off')])
    immutable_dump(run / 'audits/off_reuse_audit.json', audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ['provenance','numerical_equivalence']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
