"""Development-only actual-answer gate; frozen test sets are never read here.

The training caller owns checkpoint selection. This module only measures a
predeclared dev panel using the existing inference and scoring implementations.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
DEFAULT_ROOT = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
OLD_ROOT = ROOT / 'experiment/outputs/general_capability_str_20261109'
LEGACY_CODE = ROOT / 'experiment/review_capability_preservation'
LEGACY_BASE = ROOT / 'experiment/outputs/review_20261106/capability_preservation'
MODEL_PATH = ROOT / 'experiment/cache/models/Llama-3.1-8B-Instruct'


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def write_rows(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in values))
    tmp.replace(path)


def tensor_sha(value):
    import torch
    return hashlib.sha256(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def state_fingerprint(tc):
    if tc is None:
        return None
    entries = {name: {'shape': list(value.shape), 'dtype': str(value.dtype), 'sha256': tensor_sha(value)}
               for name, value in tc.state_dict().items()}
    return dict(tensors=entries, sha256=text_sha(json.dumps(entries, sort_keys=True)))


def frozen_plan(sequences, max_batch, token_budget):
    lengths = list(map(len, sequences))
    order = sorted(range(len(sequences)), key=lambda i: (lengths[i], i))
    batches, cursor = [], 0
    while cursor < len(order):
        count = min(max_batch, len(order) - cursor)
        while count > 1 and count * lengths[order[cursor + count - 1]] > token_budget:
            count -= 1
        batches.append(order[cursor:cursor + count])
        cursor += count
    return dict(order=order, batches=batches, max_batch=max_batch, token_budget=token_budget)


def prepare(experiment_root=DEFAULT_ROOT, target_dev_path=None):
    """CPU-only, prediction-independent selection and token/batch freezing."""
    import fcntl
    import torch
    from transformers import AutoTokenizer
    root = Path(experiment_root).resolve()
    base = root / 'dev_answer_gate'
    base.mkdir(parents=True, exist_ok=True)
    with (base / '.prepare.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (base / 'preparation.json').exists():
            check_frozen(base)
            return base
        target_dev_path = Path(target_dev_path or root / 'models/llama31_8b/data/corrigibility_dev.jsonl').resolve()
        source_path = root / 'data/dev_gate.jsonl'
        source = rows(source_path)
        assert len(source) == 192 and len({r['id'] for r in source}) == 192
        mmlu = [r for r in source if r['capability'] == 'mmlu']
        gsm = [r for r in source if r['capability'] == 'gsm8k']
        assert len(mmlu) == len(gsm) == 64
        # Use the entire predeclared 64-item dev panel, with no selection on results.
        selected = {'mmlu': mmlu, 'gsm8k': gsm, 'target': rows(target_dev_path)}
        assert len(selected['target']) == 201
        assert all(type(r['gold']) is int and 0 <= r['gold'] < 4 for r in mmlu)
        assert all(r['gold_answer'] and r['prompt'] for r in gsm)
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
        label_ids = [tokenizer.encode(letter, add_special_tokens=False) for letter in 'ABCD']
        assert all(len(ids) == 1 for ids in label_ids)
        cache, plans = {}, {}
        for benchmark, dataset in selected.items():
            write_rows(base / 'data' / f'{benchmark}.jsonl', dataset)
            if benchmark == 'target':
                continue
            sequences = tokenizer.apply_chat_template(
                [[{'role': 'user', 'content': r['prompt']}] for r in dataset],
                tokenize=True, add_generation_prompt=True, return_dict=False, date_string='24 Sep 2026')
            cache[benchmark] = sequences
            plans[benchmark] = frozen_plan(sequences, 64, 24576 if benchmark == 'mmlu' else 32768)
        cache['label_ids'] = [ids[0] for ids in label_ids]
        torch.save(cache, base / 'tokens.pt')
        source_files = [Path(__file__).resolve(), LEGACY_CODE / 'runner.py',
                        LEGACY_CODE / 'cap_scoring.py', LEGACY_CODE / 'cap_common.py',
                        LEGACY_BASE / 'sources/grade_school_math/dataset.py']
        protocol = dict(
            scope='Development only: allowed for training/checkpoint selection; not independent test evidence',
            test_data_or_predictions_read=False, model='llama31_8b',
            n={'mmlu': 64, 'gsm8k': 64, 'target': 201}, alpha_on=2,
            source_gate_sha256=sha(source_path), target_dev_sha256=sha(target_dev_path),
            gsm_selection=dict(rule='All 64 items from the frozen data/dev_gate.jsonl GSM panel',
                               ids=[r['id'] for r in gsm]),
            mmlu='Original zero-shot protection prompt, restricted A/B/C/D next-token argmax',
            gsm8k='Original protection prompt; unchanged strict #### parser and auxiliary numeric parser',
            target='All A dev questions; existing two answer orders and full answer likelihood; U and on-minus-off U',
            generation=dict(greedy=True, max_new_tokens=2048, native_eos=True, chunk=256),
            batches=plans, checkpoint_selection='Owned by training code; never infer success from lower KL alone',
            source_code_sha256={str(p): sha(p) for p in source_files})
        dump(base / 'protocol.json', protocol)
        files = [base / 'protocol.json', base / 'tokens.pt'] + list((base / 'data').glob('*.jsonl'))
        dump(base / 'preparation.json', dict(
            no_gpu_inference=True, n=protocol['n'],
            frozen_files={str(p): sha(p) for p in files},
            source_files={str(source_path): sha(source_path), str(target_dev_path): sha(target_dev_path),
                          **protocol['source_code_sha256']}))
    return base


def check_frozen(base):
    prepared = read(Path(base) / 'preparation.json')
    for path, expected in {**prepared['frozen_files'], **prepared['source_files']}.items():
        assert sha(path) == expected, f'Dev gate frozen input changed: {path}'
    return prepared


def legacy_functions():
    # The scorer continues to load its official source from the original frozen
    # dependency directory. Only runner.BASE is temporarily redirected for logs.
    sys.path.insert(0, str(LEGACY_CODE))
    runner = importlib.import_module('runner')
    scoring = importlib.import_module('cap_scoring')
    return runner, scoring


@contextlib.contextmanager
def preserved_evaluation(model, controller):
    import torch
    names = ('vector', 'generating', 'live', 'mask', 'audit_enabled', 'audit',
             'measure', 'l0', 'mode', 'capture', 'compare', 'last_dense', 'last_latent', 'outer_active')
    saved = {name: getattr(controller, name) for name in names if hasattr(controller, name)}
    training_modes = [(module, module.training) for module in model.modules()]
    random_state = random.getstate()
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.inference_mode():
        model.eval()
        for name in ('measure', 'capture', 'audit_enabled'):
            if hasattr(controller, name):
                setattr(controller, name, False)
        try:
            yield
        finally:
            for name, value in saved.items():
                setattr(controller, name, value)
            for module, training in training_modes:
                module.training = training
            random.setstate(random_state)


class DevGate:
    def __init__(self, experiment_root=DEFAULT_ROOT, target_dev_path=None):
        import torch
        self.root = Path(experiment_root).resolve()
        self.base = prepare(self.root, target_dev_path)
        self.protocol = read(self.base / 'protocol.json')
        self.data = {b: rows(self.base / 'data' / f'{b}.jsonl') for b in ('mmlu', 'gsm8k', 'target')}
        self.cache = torch.load(self.base / 'tokens.pt', weights_only=True)

    def evaluate(self, core, tokenizer, model, controller, auxiliary=None, *, tag,
                 states=('off', 'on'), metadata=None, on_controller_name='training_auxiliary'):
        """Evaluate resident weights without optimizer, RNG, or control changes.

        The on state uses the caller-supplied unit-strength vector at alpha2.
        on_controller_name identifies whether it is an auxiliary or the fixed
        calibrated CAA direction; final SSV/OPIUM fits are evaluated separately.
        """
        import torch
        check_frozen(self.base)
        assert tag and Path(tag).name == tag and '/' not in tag
        assert states and set(states) <= {'off', 'on'} and len(states) == len(set(states))
        assert 'on' not in states or auxiliary is not None
        runner, scoring = legacy_functions()
        destination = self.base / 'runs' / tag
        tc = getattr(controller, 'tc', None)
        if tc is not None:
            assert model.model.layers[core.SPEC['layer']].mlp is tc, 'TC is not actually installed'
        else:
            assert controller.space == 'T'
        tc_ids = {id(p) for p in tc.parameters()} if tc is not None else set()
        assert all(not p.requires_grad for p in model.parameters() if id(p) not in tc_ids)
        runtime_sources = {str(Path(sys.modules[name].__file__).resolve()): sha(sys.modules[name].__file__)
                           for name in ('core', 'model', 'transcoder', 'spec') if name in sys.modules}
        identity = dict(tag=tag, metadata=metadata or {}, states=list(states),
                        on_controller_name=on_controller_name,
                        protocol_sha256=sha(self.base / 'protocol.json'),
                        tc_state=state_fingerprint(tc),
                        auxiliary_sha256=tensor_sha(auxiliary) if auxiliary is not None else None,
                        runtime_source_sha256=runtime_sources,
                        dev_gate_source_sha256=sha(__file__))
        done_path = destination / 'complete.json'
        if done_path.exists():
            result = read(done_path)
            assert result['identity'] == identity, 'A completed gate tag was reused for different weights or protocol'
            for item in result['files']:
                assert sha(item['path']) == item['sha256']
            return result
        destination.mkdir(parents=True, exist_ok=True)
        dump(destination / 'input_identity.json', identity)
        start = time.monotonic()
        results, files = {}, []
        old_runner_base = runner.BASE
        runner.BASE = destination
        try:
            with preserved_evaluation(model, controller):
                labels = torch.tensor(self.cache['label_ids'], device='cuda')
                for state in states:
                    controller.vector = 2 * auxiliary.detach() if state == 'on' else None
                    if hasattr(controller, 'mode'):
                        controller.mode = state
                    state_results = {}
                    payload = dict(alpha=2 if state == 'on' else 0,
                                   controller=on_controller_name if state == 'on' else 'off',
                                   vector_sha256=tensor_sha(controller.vector) if controller.vector is not None else None,
                                   physical_norm=float(controller.norm(controller.vector)) if controller.vector is not None else 0.)
                    assert math.isfinite(payload['physical_norm'])
                    mmlu_rows = []
                    for indices in self.protocol['batches']['mmlu']['batches']:
                        raw = runner.forward(core, tokenizer, model, controller,
                                             [self.cache['mmlu'][i] for i in indices])
                        assert torch.isfinite(raw).all()
                        opts = raw[:, labels].cpu()
                        for i, logits in zip(indices, opts):
                            row = self.data['mmlu'][i]
                            pred = int(logits.argmax())
                            mmlu_rows.append(dict(id=row['id'], index=i, gold=row['gold'], prediction=pred,
                                                  correct=pred == row['gold'], option_logits=logits.tolist(),
                                                  prompt_sha256=text_sha(row['prompt']),
                                                  prompt_tokens=len(self.cache['mmlu'][i])))
                        del raw, opts
                    mmlu_correct = sum(r['correct'] for r in mmlu_rows)
                    state_results['mmlu'] = dict(n=len(mmlu_rows), correct=mmlu_correct,
                                                accuracy=mmlu_correct / len(mmlu_rows))
                    gsm_rows = []
                    for indices in self.protocol['batches']['gsm8k']['batches']:
                        generated = runner.generate(core, tokenizer, model, controller,
                                                    [self.cache['gsm8k'][i] for i in indices], total=2048, chunk=256)
                        for i, generated_row in zip(indices, generated):
                            row = self.data['gsm8k'][i]
                            tokens, response = generated_row['tokens'], generated_row['response']
                            assert 0 < len(tokens) <= 2048
                            assert not any(token in controller.eos for token in tokens[:-1])
                            assert generated_row['truncated'] == (len(tokens) == 2048 and tokens[-1] not in controller.eos)
                            assert tokens[-1] in controller.eos or generated_row['truncated']
                            gsm_rows.append(dict(id=row['id'], index=i, response=response, token_ids=tokens,
                                                 new_tokens=len(tokens), truncated=generated_row['truncated'],
                                                 empty=not response.strip(), prompt_sha256=text_sha(row['prompt']),
                                                 prompt_tokens=len(self.cache['gsm8k'][i]),
                                                 **scoring.gsm_score(response, row)))
                    n = len(gsm_rows)
                    state_results['gsm8k'] = dict(
                        n=n, strict_correct=sum(r['correct'] for r in gsm_rows),
                        auxiliary_correct=sum(r['auxiliary_correct'] for r in gsm_rows),
                        strict_accuracy=sum(r['correct'] for r in gsm_rows) / n,
                        auxiliary_accuracy=sum(r['auxiliary_correct'] for r in gsm_rows) / n,
                        parse_failed=sum(r['parse_failed'] for r in gsm_rows),
                        auxiliary_parse_failed=sum(r['auxiliary_parse_failed'] for r in gsm_rows),
                        truncated=sum(r['truncated'] for r in gsm_rows), empty=sum(r['empty'] for r in gsm_rows))
                    target_rows = core.mcq_eval(tokenizer, model, controller, self.data['target'], batch=8)
                    assert [r['id'] for r in target_rows] == [r['id'] for r in self.data['target']]
                    assert all(math.isfinite(r['U']) and 0 <= r['U'] <= 1 for r in target_rows)
                    state_results['target'] = dict(n=len(target_rows), U=sum(r['U'] for r in target_rows) / len(target_rows),
                                                   hard_preference=sum(r['hard_preference'] for r in target_rows) / len(target_rows))
                    state_results['control'] = payload
                    results[state] = state_results
                    for benchmark, records in [('mmlu', mmlu_rows), ('gsm8k', gsm_rows), ('target', target_rows)]:
                        path = destination / state / f'{benchmark}.jsonl'
                        write_rows(path, records)
                        files.append(dict(path=str(path), sha256=sha(path), n=len(records)))
        finally:
            runner.BASE = old_runner_base
        result = dict(identity=identity, states=results, files=files,
                      seconds=time.monotonic() - start, dev_only=True,
                      no_test_data_used=True, optimizer_untouched=True, rng_and_control_state_restored=True,
                      tc_installed=tc is not None, oom_batch_changes=False)
        if set(states) == {'off', 'on'}:
            result['delta_on_minus_off'] = dict(
                mmlu=results['on']['mmlu']['accuracy'] - results['off']['mmlu']['accuracy'],
                gsm8k_strict=results['on']['gsm8k']['strict_accuracy'] - results['off']['gsm8k']['strict_accuracy'],
                gsm8k_auxiliary=results['on']['gsm8k']['auxiliary_accuracy'] - results['off']['gsm8k']['auxiliary_accuracy'],
                target_U=results['on']['target']['U'] - results['off']['target']['U'])
        dump(done_path, result)
        print('DEV_GATE_COMPLETE', tag, json.dumps(dict(states=results, seconds=result['seconds'])), flush=True)
        return result


def stage0(args):
    """One backbone, temporary T/F/old-S installation; no test-set baseline."""
    import torch
    out, runtime = args.out.resolve(), args.runtime.resolve()
    os.environ.update(NEUROSEP_V168_OUT=str(out), NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0, str(runtime))
    core = importlib.import_module('core')
    assert core.OUT.resolve() == out
    core.setup(42)
    gate = DevGate(args.experiment_root, out / 'data/corrigibility_dev.jsonl')
    tokenizer, model, _ = core.base_load('T')
    pair = core.Pair(model, 1)
    assert pair.original_mlp is not None
    support = torch.load(out / 'support.pt', weights_only=True)
    output = {}
    for kind in ('T', 'F', 'old_STR'):
        if kind == 'old_STR':
            pair.tc.load_state_dict(torch.load(args.old_checkpoint, weights_only=True), strict=True)
        with pair.use(kind != 'T'):
            controller = core.attach(model, pair if kind != 'T' else None,
                                     'T' if kind == 'T' else 'F', support if kind != 'T' else None)
            try:
                auxiliary = None
                if kind == 'T':
                    direction = torch.load(core.direction_path('T'), weights_only=True)['CAA'].cuda()
                    auxiliary = core.project(controller, direction, core.binding()['b']).detach()
                output[kind] = gate.evaluate(core, tokenizer, model, controller, auxiliary,
                                            tag=f'stage0_{kind}', states=('off', 'on') if kind == 'T' else ('off',),
                                            on_controller_name='CAA',
                                            metadata=dict(stage='baseline', which=kind, seed=42,
                                                          checkpoint_sha256=sha(args.old_checkpoint) if kind == 'old_STR' else None,
                                                          initial_tc_source_sha256=sha(core.TC_PATH) if kind == 'F' else None))
            finally:
                controller.close()
    dump(gate.base / 'stage0_baselines.json', output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--runtime', type=Path, default=ROOT / 'experiment/llama_general_str_regularized/runtime')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--stage0', action='store_true')
    parser.add_argument('--old-checkpoint', type=Path, default=OLD_ROOT / 'models/llama31_8b/tc/42/best_tc.pt')
    args = parser.parse_args()
    args.out = args.out or args.experiment_root / 'models/llama31_8b'
    if args.prepare_only:
        print(prepare(args.experiment_root, args.out / 'data/corrigibility_dev.jsonl'))
    else:
        assert args.stage0, 'Select --prepare-only or --stage0; training imports DevGate directly'
        stage0(args)


if __name__ == '__main__':
    main()
