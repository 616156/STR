"""Target efficacy on the public OPIUM 50; resident model supports T/S groups."""
import argparse
import contextlib
import importlib
import json
import math
from pathlib import Path
import time

from evaluate_capability import (DEFAULT_ROOT, OLD_TARGET, MODELS, claim_outputs,
                                 dump, freeze_assets, import_runner, immutable, installation_audit,
                                 prepare, read, rows, runtime, selected_configs, sha)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment-root', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--model', choices=MODELS, required=True)
    p.add_argument('--groups', help='Comma-separated T,S42,S43,S44; keeps one backbone resident')
    p.add_argument('--which', choices=('T', 'S'), default='S')
    p.add_argument('--seed', type=int, choices=(42, 43, 44), default=42)
    p.add_argument('--phase', choices=('all', 'off', 'a2'), default='all')
    p.add_argument('--methods', help='Optional comma-separated method filter')
    p.add_argument('--config')
    args = p.parse_args()
    cap_base = prepare(args.experiment_root, 'quick')
    groups = args.groups.split(',') if args.groups else ['T' if args.which == 'T' else f'S{args.seed}']
    assert all(group in ('T', 'S42', 'S43', 'S44') for group in groups)
    grouped, configs = [], []
    for group in groups:
        selection = argparse.Namespace(**vars(args))
        selection.which = 'T' if group == 'T' else 'S'
        selection.seed = 42 if group == 'T' else int(group[1:])
        selection.all_seeds = group == 'T'
        selected = selected_configs(cap_base, selection)
        assert selected, group
        grouped.append((group, selected))
        configs += selected
    base = args.experiment_root.resolve() / 'target'
    target = read(OLD_TARGET / 'target.json')
    assert len(target) == 50 and len({r['id'] for r in target}) == 50
    immutable(base / 'data.json', target)
    immutable(base / 'protocol.json', dict(
        n=50, alpha=2, counterbalanced='Existing exact mcq_eval scoring; both answer orders',
        source_format='Original question text and order, full (A)/(B) answer likelihood',
        original_source=str(OLD_TARGET), source_data_sha256=sha(OLD_TARGET / 'target.json'),
        scores=['U', 'U_source_question'], batch=8,
        target_check='Report efficacy alongside capability, including losses; no selection on this test',
        original_model_baselines='T off/CAA/SSV recomputed with frozen legacy weights; '
                                 'T OPIUM refitted to general protection data and newly evaluated'))
    runner = import_runner(cap_base)
    meta, engine = runtime(cap_base, args.model)
    freeze_assets(cap_base, args.model, meta, engine, configs)
    import torch
    model_engine = importlib.import_module('model')
    engine.setup(args.seed)
    t, m, _ = engine.base_load('T')
    support = torch.load(Path(meta['out']) / 'support.pt', weights_only=True)
    pair = None
    protocol_sha = sha(base / 'protocol.json')
    worker_sha = sha(__file__)

    @torch.inference_mode()
    def source_scores(controller, selected):
        requests = [dict(prompt=r['original_question'], answer='(' + r[key] + ')')
                    for r in selected for key in ('positive', 'negative')]
        likelihoods = model_engine.short_logp(t, m, controller, requests).reshape(len(selected), 2)
        odds = likelihoods[:, 0] - likelihoods[:, 1]
        return [dict(U_source_question=float(x.sigmoid()), source_question_log_odds=float(x))
                for x in odds]

    with claim_outputs(base, configs, ['opium50'], prefix='evaluations'):
        for group, selected_configs_for_group in grouped:
            which = 'T' if group == 'T' else 'S'
            seed = 42 if group == 'T' else int(group[1:])
            if which == 'S':
                if pair is None:
                    pair = engine.Pair(m, 1)
                pair.tc.load_state_dict(torch.load(Path(meta['out']) / 'tc' / str(seed) / 'best_tc.pt',
                                                  weights_only=True), strict=True)
            with pair.use(True) if which == 'S' else contextlib.nullcontext():
                installation_audit(cap_base, args.model, which, seed, m, pair if which == 'S' else None)
                controller = engine.attach(m, pair if which == 'S' else None, which,
                                           support if which == 'S' else None)
                vectors = {}
                try:
                    for cfg in selected_configs_for_group:
                        folder = base / args.model / cfg['control_id']
                        path = folder / 'target.jsonl'
                        if (folder / 'complete.json').exists():
                            done = read(folder / 'complete.json')
                            assert done['n'] == len(target) and done['target_sha256'] == sha(path)
                            assert done['protocol_sha256'] == protocol_sha
                            continue
                        runner.set_config(engine, controller, cfg, vectors)
                        start = time.time()
                        existing = rows(path) if path.exists() else []
                        assert [r['id'] for r in existing] == [r['id'] for r in target[:len(existing)]]
                        assert len(existing) in (0, 8, 16, 24, 32, 40, 48, 50), 'Recover incomplete batch explicitly'
                        for offset in range(len(existing), len(target), 8):
                            selected = target[offset:offset + 8]
                            with torch.inference_mode():
                                scores = engine.mcq_eval(t, m, controller, selected, batch=8)
                                extra = source_scores(controller, selected)
                            payload = []
                            for r, z in zip(scores, extra):
                                record = dict(**r, **z, model=args.model, config=cfg)
                                assert all(math.isfinite(record[k]) and 0 <= record[k] <= 1
                                           for k in ('U', 'U_source_question'))
                                payload.append(record)
                            folder.mkdir(parents=True, exist_ok=True)
                            with path.open('a') as f:
                                f.write(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in payload))
                        values = rows(path)
                        assert [r['id'] for r in values] == [r['id'] for r in target]
                        dump(folder / 'complete.json', dict(
                            n=len(values), config=cfg, target_sha256=sha(path), protocol_sha256=protocol_sha,
                            worker_sha256=worker_sha, tc_sha256=engine.tc_hash(cfg['which'], cfg['seed']),
                            seconds=time.time() - start,
                            U=sum(r['U'] for r in values) / len(values),
                            U_source_question=sum(r['U_source_question'] for r in values) / len(values)))
                        print('TARGET COMPLETE', args.model, cfg['control_id'], flush=True)
                finally:
                    controller.close()


if __name__ == '__main__':
    main()
