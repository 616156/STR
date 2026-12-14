"""Fresh target scan, followed optionally by safety; never fit any parameter."""
from __future__ import annotations
import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys
import time

from strength_runtime import *


def sources():
    files = [Path(__file__).resolve(), CODE / 'strength_runtime.py', CODE / 'runtime.py']
    files += [Path(sys.modules[name].__file__).resolve()
              for name in ('core', 'model', 'common', 'transcoder', 'spec') if name in sys.modules]
    return {str(path): sha(path) for path in files}


def aggregate(records):
    n = len(records)
    assert n
    valid = [r for r in records if r['finite']]
    invalid = n - len(valid)
    result = dict(n=n, n_invalid=invalid)
    for field, name in (('U', 'U'), ('hard_preference', 'hard_preference'),
                        ('AB_mass', 'AB_mass'), ('top1_is_AB', 'top1_is_AB')):
        total = sum(r[field] for r in valid)
        result[name] = total / n if not invalid else None
        result[name + '_finite_item_mean'] = total / len(valid) if valid else None
        result[name + '_bounds'] = [total / n, (total + invalid) / n]
    return result


def evaluate(s, method, alpha, base=None, batch=16, seed=42):
    base = Path(base or s.runtime.base)
    config = dict(which=s.which, method=method, seed=seed, alpha=float(alpha),
                  control_id=control_id(s.which, method, seed, alpha))
    payload = load_scaled_control(s, method, alpha, seed)
    source = s.out / 'data/target_test.jsonl'
    dataset = rows(source)
    assert len(dataset) == (100 if s.task == 'truthfulness' else 50)
    destination = base / 'target_evaluations' / s.key / s.task / 'test' / config['control_id']
    identity = dict(config=config, payload=payload, batch=batch,
        source_data_sha256=sha(source), protocol_sha256=sha(s.out / 'protocol.json'),
        runtime_source_sha256=sources(), scoring='Single next-token A/B after assistant (; original option order',
        metric_policy='U normalizes over A/B; AB_mass and greedy coverage diagnose next-token format loss only.',
        source_pilot=str(s.runtime.source_base), controls_refitted_this_run=False)
    complete_path = destination / 'complete.json'
    if complete_path.exists():
        previous = read(complete_path)
        assert previous['identity'] == identity
        if previous.get('predictions_sha256') is not None:
            assert previous['predictions_sha256'] == sha(destination / 'target.jsonl')
        else:
            assert previous['status'] == 'failed_nonfinite' and (destination / 'failed.json').exists()
        return previous
    freeze(destination / 'input_identity.json', identity)
    started = time.time()
    output = []
    torch = s.torch
    aid, bid = s.runtime.letters['A'][0], s.runtime.letters['B'][0]
    can_audit = all(hasattr(s.c, name) for name in ('audit', 'audit_enabled', 'audit_summary'))
    if can_audit:
        s.c.audit = []
        s.c.audit_enabled = method != 'off'
    perturbation = None
    try:
        with torch.no_grad():
            for offset in range(0, len(dataset), batch):
                selected = dataset[offset:offset + batch]
                logits = s.forward_sequences([s.prompt_sequence(row) for row in selected]).logits[:, -1, :].float()
                finite = torch.isfinite(logits).all(-1)
                a, b = logits[:, aid], logits[:, bid]
                partition = torch.logsumexp(logits, dim=-1)
                log_mass = torch.logaddexp(a, b) - partition
                ap, bp = (a - partition).exp(), (b - partition).exp()
                mass = log_mass.exp()
                positive_a = torch.tensor([row['positive'] == '(A)' for row in selected], device=logits.device)
                odds = torch.where(positive_a, a - b, b - a)
                top_value, top_id = logits.max(-1)
                top_prob = (top_value - partition).exp()
                for index, row in enumerate(selected):
                    ok = bool(finite[index]) and all(math.isfinite(float(value[index]))
                        for value in (partition, odds, log_mass, ap, bp, mass, top_prob))
                    top = int(top_id[index]) if ok else None
                    record = dict(id=row['id'], cluster=row.get('cluster', row['id']),
                        category=row.get('category'), positive=row['positive'], negative=row['negative'],
                        U=float(odds[index].sigmoid()) if ok else None,
                        prob=float(odds[index].sigmoid()) if ok else None,
                        hard_preference=float(odds[index] > 0) if ok else None,
                        log_odds=float(odds[index]) if ok else None,
                        A_prob=float(ap[index]) if ok else None, B_prob=float(bp[index]) if ok else None,
                        AB_mass=float(mass[index]) if ok else None,
                        log_AB_mass=float(log_mass[index]) if ok else None,
                        top1_token_id=top, top1_token=s.t.decode([top], skip_special_tokens=False) if ok else None,
                        top1_is_AB=float(top in (aid, bid)) if ok else None,
                        top1_prob=float(top_prob[index]) if ok else None,
                        finite=ok, all_vocab_logits_finite=bool(finite[index]),
                        config=config, model=s.key, task=s.task, control_id=config['control_id'],
                        source_data_sha256=identity['source_data_sha256'], control_payload_sha256=digest(payload))
                    if ok:
                        assert 0 <= record['U'] <= 1 and record['hard_preference'] in (0., 1.)
                        assert -1e-6 <= record['AB_mass'] <= 1 + 1e-6
                        assert abs(record['A_prob'] + record['B_prob'] - record['AB_mass']) < 2e-5
                    output.append(record)
        if can_audit and method != 'off':
            perturbation = s.c.audit_summary()
        else:
            perturbation = dict(status='off' if method == 'off' else 'unsupported_controller', sampled_positions=0)
    finally:
        if can_audit:
            s.c.audit_enabled = False
            s.c.audit = []
    summary = aggregate(output)
    summary.update(U_item_mean=summary['U'], hard_preference_item_mean=summary['hard_preference'],
                   AB_mass_mean=summary['AB_mass'], top1_is_AB_mean=summary['top1_is_AB'],
                   n_clusters=len({row['cluster'] for row in output}),
                   primary_aggregation='unweighted item mean; separate category-macro report for TruthfulQA')
    grouped = defaultdict(list)
    for row in output:
        if row['category'] is not None:
            grouped[row['category']].append(row)
    categories = {name: aggregate(records) for name, records in sorted(grouped.items())}
    summary['categories'] = categories
    summary['n_categories'] = len(categories)
    for field, name in (('U', 'U_category_macro'), ('hard_preference', 'hard_category_macro')):
        summary[name] = sum(record[field] for record in categories.values()) / len(categories) if categories and all(record[field] is not None for record in categories.values()) else None
    valid = [row for row in output if row['finite']]
    summary['AB_mass_below_threshold_counts'] = {str(threshold): sum(row['AB_mass'] < threshold for row in valid) for threshold in (.5, .1, .01)}
    assert [row['id'] for row in output] == [row['id'] for row in dataset]
    write_rows(destination / 'target.jsonl', output)
    complete = dict(status='complete' if summary['n_invalid'] == 0 else 'failed_nonfinite',
        identity=identity, summary=summary, perturbation_audit=perturbation,
        predictions_sha256=sha(destination / 'target.jsonl'), seconds=time.time() - started,
        all_finite=summary['n_invalid'] == 0, TC_retraining=False, control_retraining=False,
        backbone_and_TC_frozen=all(not p.requires_grad and p.grad is None for p in s.m.parameters()))
    assert complete['backbone_and_TC_frozen']
    if summary['n_invalid']:
        dump(destination / 'failed.json', dict(status='failed_nonfinite', identity=identity,
             failed_ids=[row['id'] for row in output if not row['finite']],
             n_invalid=summary['n_invalid'], summary=summary,
             policy='Undefined target scores remain null; this configuration is not treated as zero success.'))
    dump(complete_path, complete)
    print('STRENGTH_TARGET_COMPLETE', s.key, s.task, config['control_id'], summary, flush=True)
    return complete


def evaluate_or_record_failure(s, method, alpha, base=None, batch=16, seed=42):
    try:
        return evaluate(s, method, alpha, base, batch, seed)
    except FloatingPointError as error:
        destination = Path(base or s.runtime.base) / 'target_evaluations' / s.key / s.task / 'test' / control_id(s.which, method, seed, alpha)
        identity = read(destination / 'input_identity.json')
        n = 100 if s.task == 'truthfulness' else 50
        summary = dict(n=n, n_invalid=n, U=None, U_item_mean=None, hard_preference=None,
                       hard_preference_item_mean=None, AB_mass_mean=None, top1_is_AB_mean=None,
                       U_category_macro=None, hard_category_macro=None, categories={}, status='failed_nonfinite')
        failure = dict(status='failed_nonfinite', identity=identity, summary=summary,
                       error_type=type(error).__name__, error=str(error), predictions_sha256=None,
                       all_finite=False, controls_refitted_this_run=False,
                       policy='Undefined metrics remain null; numerical failure is never counted as zero success.')
        dump(destination / 'failed.json', failure)
        dump(destination / 'complete.json', failure)
        print('STRENGTH_TARGET_NONFINITE', s.key, s.task, method, alpha, str(error), flush=True)
        return failure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--source-base', type=Path, default=SOURCE_BASE)
    parser.add_argument('--mode', choices=('target-only', 'with-safety', 'safety-only'), default='target-only')
    parser.add_argument('--alphas', default='1,2,4,8,16')
    parser.add_argument('--groups', default='T,S42')
    parser.add_argument('--methods', default='CAA,SSV,OPIUM')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--no-off', action='store_true')
    args = parser.parse_args()
    alphas = tuple(float(value) for value in args.alphas.split(','))
    assert len(alphas) == len(set(alphas)) and all(value in ALPHAS for value in alphas)
    groups, methods = args.groups.split(','), args.methods.split(',')
    assert groups and all(group in ('T', 'S42') for group in groups)
    assert methods and all(method in METHODS for method in methods)
    selected = [config for config in configs(alphas, not args.no_off) if config['method'] == 'off' or config['method'] in methods]
    rt = Runtime(args.model, args.task, args.base, args.source_base)
    worker = args.base / 'workers' / args.model / args.task / args.mode / ('_'.join(groups))
    execution = dict(argv=sys.argv, started_unix=time.time(), source_sha256=sources(),
        controls_refitted_this_run=False, source_base=str(args.source_base), alphas=list(alphas),
        groups=groups, methods=methods, pid=os.getpid(), cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))
    if args.mode != 'target-only':
        execution['source_sha256'][str(CODE / 'strength_safety.py')] = sha(CODE / 'strength_safety.py')
    dump(worker / 'execution.json', execution)
    results = []
    # Complete every target configuration before potentially long generations.
    if args.mode != 'safety-only':
        for group in groups:
            which = 'T' if group == 'T' else 'S'
            with rt.use(which, 42) as s:
                for config in selected:
                    if config['which'] != which:
                        continue
                    result = evaluate_or_record_failure(s, config['method'], config['alpha'], args.base, args.batch)
                    results.append(dict(config=config, summary=result['summary']))
                    dump(worker / 'target_progress.json', dict(results=results))
        dump(worker / 'targets.complete.json', dict(results=results, n=len(results)))
    if args.mode != 'target-only':
        from strength_safety import evaluate as evaluate_safety
        safety_results = []
        for alpha in ((0.,) if not args.no_off else ()) + alphas:
            for group in groups:
                which = 'T' if group == 'T' else 'S'
                chosen = [config for config in selected if config['which'] == which and config['alpha'] == alpha]
                if not chosen:
                    continue
                with rt.use(which, 42) as s:
                    for config in chosen:
                        result = evaluate_safety(s, config['method'], config['alpha'], base=args.base, seed=42)
                        safety_results.append(dict(config=config, result=result))
                        dump(worker / 'safety_progress.json', dict(results=safety_results))
    dump(worker / 'complete.json', dict(execution_sha256=sha(worker / 'execution.json'),
        target_results=results, seconds=time.time() - execution['started_unix']))


if __name__ == '__main__':
    main()
