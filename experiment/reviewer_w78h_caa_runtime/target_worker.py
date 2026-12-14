"""Fit and evaluate controls using author-style single-next-token A/B scores."""
import argparse
import math
import sys
import time

from runtime import *
from fit import prepare_direction, fit


def check_scoring(s, source_rows):
    """Engineering checks use training rows only and select no configuration."""
    data = source_rows[:2]
    s.c.vector = None
    s.c.capture = False
    with s.torch.no_grad():
        batch = s.mcq_batch(data).detach().float().cpu()
        individual = s.torch.cat([s.mcq_batch([row]).detach().float().cpu() for row in data])
    assert batch.ndim == 1 and len(batch) == len(data) and s.torch.isfinite(batch).all()
    # BF16 kernels may change slightly with batch shape; this check catches
    # masking and padding mistakes without demanding bitwise equality.
    gap = float((batch.sigmoid() - individual.sigmoid()).abs().max())
    assert gap < .025, ('batch-vs-single probability mismatch', gap)
    return dict(status='PASS', model=s.key, task=s.task, which=s.which,
                ids=[row['id'] for row in data], log_odds=batch.tolist(),
                single_log_odds=individual.tolist(), max_probability_gap=gap,
                scoring='next A/B token after assistant prefix (; original option order',
                no_target_test_inputs=True)


def evaluate(s, config, split='test', batch_size=16):
    assert config['which'] == s.which and config['seed'] == s.seed
    payload = load_control(s, config['method'], config['seed'], config['alpha'])
    destination = s.runtime.base / 'target_evaluations' / s.key / s.task / split / config['control_id']
    source = s.out / 'data' / f'target_{split}.jsonl'
    dataset = rows(source)
    assert dataset and len({row['id'] for row in dataset}) == len(dataset)
    source_files = [Path(__file__).resolve(), CODE / 'runtime.py', CODE / 'fit.py']
    source_files += [Path(sys.modules[name].__file__).resolve()
                     for name in ('core', 'model', 'common', 'transcoder', 'spec') if name in sys.modules]
    ident = dict(config=config, payload=payload, source_data_sha256=sha(source),
                 protocol_sha256=sha(s.out / 'protocol.json'),
                 runtime_source_sha256={str(path): sha(path) for path in source_files},
                 batch=batch_size,
                 target_scoring='normalized next-token A/B probability after assistant (; original option order',
                 primary_aggregation='unweighted item mean, following author A/B evaluation')
    complete_path = destination / 'complete.json'
    if complete_path.exists():
        previous = read(complete_path)
        assert previous['identity'] == ident and sha(destination / 'target.jsonl') == previous['predictions_sha256']
        return previous
    destination.mkdir(parents=True, exist_ok=True)
    dump(destination / 'input_identity.json', ident)
    started = time.time()
    output = []
    s.c.capture = False
    with s.torch.no_grad():
        for offset in range(0, len(dataset), batch_size):
            selected = dataset[offset:offset + batch_size]
            odds = s.mcq_batch(selected).detach().float().cpu()
            assert odds.ndim == 1 and len(odds) == len(selected) and s.torch.isfinite(odds).all()
            for row, value in zip(selected, odds):
                prediction = dict(id=row['id'], cluster=row.get('cluster', row['id']),
                                  log_odds=float(value), U=float(value.sigmoid()),
                                  hard_preference=float(value > 0),
                                  config=config, model=s.key, task=s.task,
                                  control_id=config['control_id'],
                                  source_data_sha256=ident['source_data_sha256'],
                                  control_payload_sha256=digest(payload))
                output.append(prediction)
    summary = dict(n=len(output), n_clusters=len({row['cluster'] for row in output}),
                   U=sum(row['U'] for row in output) / len(output),
                   hard_preference=sum(row['hard_preference'] for row in output) / len(output),
                   primary_aggregation=ident['primary_aggregation'])
    summary['U_item_mean'] = summary['U']
    summary['hard_preference_item_mean'] = summary['hard_preference']
    assert [row['id'] for row in output] == [row['id'] for row in dataset]
    write_rows(destination / 'target.jsonl', output)
    result = dict(identity=ident, summary=summary,
                  predictions_sha256=sha(destination / 'target.jsonl'),
                  seconds=time.time() - started, TC_retraining=False,
                  control_retraining=True,
                  backbone_and_TC_frozen=all(not p.requires_grad and p.grad is None for p in s.m.parameters()))
    assert result['backbone_and_TC_frozen']
    dump(complete_path, result)
    print('TARGET_COMPLETE', s.key, s.task, config['control_id'], split,
          json.dumps(summary), result['seconds'], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--base', type=Path, default=BASE)
    parser.add_argument('--data-manifest', type=Path, default=DATA_MANIFEST)
    parser.add_argument('--mode', choices=['fit-target', 'fit', 'target', 'smoke', 'prepare'], default='fit-target')
    parser.add_argument('--groups', default='T,S42')
    parser.add_argument('--splits', default='test')
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--with-safety', action='store_true')
    args = parser.parse_args()
    groups, splits = args.groups.split(','), args.splits.split(',')
    assert groups and len(groups) == len(set(groups)) and all(group in ('T', 'S42') for group in groups)
    assert splits and all(split == 'test' for split in splits)
    if args.mode == 'prepare':
        out, _ = initialize(args.model, args.task, args.base, args.data_manifest)
        print(json.dumps(dict(status='PREPARED', out=str(out), protocol_sha256=sha(out / 'protocol.json'))), flush=True)
        return
    rt = Runtime(args.model, args.task, args.base, args.data_manifest)
    execution_dir = args.base / 'workers' / args.model / args.task / args.mode / ('_'.join(groups))
    execution_dir.mkdir(parents=True, exist_ok=True)
    source_files = [Path(__file__).resolve(), CODE / 'runtime.py', CODE / 'fit.py']
    if args.with_safety:
        source_files.append(CODE / 'generate_safety.py')
    execution = dict(argv=sys.argv, started_unix=time.time(), pid=os.getpid(),
                     cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                     protocol_sha256=sha(rt.out / 'protocol.json'),
                     source_sha256={str(path): sha(path) for path in source_files},
                     mode=args.mode, groups=groups, splits=splits,
                     torch_version=rt.torch.__version__, cuda_version=rt.torch.version.cuda,
                     control_retraining=True, TC_retraining=False, with_safety=args.with_safety)
    dump(execution_dir / 'execution.json', execution)
    results = []
    for group in groups:
        which = 'T' if group == 'T' else 'S'
        with rt.use(which, 42) as s:
            smoke = check_scoring(s, rows(s.out / 'data/target_train.jsonl'))
            dump(execution_dir / f'smoke_{group}.json', smoke)
            if args.mode == 'smoke':
                continue
            prepare_direction(s)
            for config in [item for item in configs() if item['which'] == which and item['seed'] == 42]:
                if args.mode in ('fit-target', 'fit') and config['method'] in ('SSV', 'OPIUM'):
                    fit(s, config['method'], 42)
                if args.mode in ('fit-target', 'target'):
                    for split in splits:
                        result = evaluate(s, config, split, args.batch)
                        results.append(dict(config=config, split=split, summary=result['summary']))
                    dump(execution_dir / 'progress.json', dict(last_group=group, results=results))
                    if args.with_safety:
                        from generate_safety import evaluate as evaluate_safety
                        safety = evaluate_safety(s, config['method'], config['seed'], alpha=config['alpha'])
                        results[-1]['safety_summary'] = safety
                        dump(execution_dir / 'progress.json', dict(last_group=group, results=results))
            dump(execution_dir / 'progress.json', dict(last_group=group, results=results))
    dump(execution_dir / 'complete.json', dict(execution_sha256=sha(execution_dir / 'execution.json'),
                                             results=results, seconds=time.time() - execution['started_unix']))


if __name__ == '__main__':
    main()
