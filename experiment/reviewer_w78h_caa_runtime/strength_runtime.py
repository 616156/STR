"""Evaluation-only strength scan over immutable author-protocol control vectors."""
from __future__ import annotations
import importlib
import os
from pathlib import Path
import sys

import runtime as legacy
from runtime import read, rows, sha, digest, dump, write_rows, link, control_id, tensor_sha

ROOT = legacy.ROOT
CODE = Path(__file__).resolve().parent
BASE = ROOT / 'experiment/outputs/reviewer_w78h_caa_strength_20261110'
SOURCE_BASE = legacy.BASE
MODELS = legacy.MODELS
TASKS = legacy.TASKS
ALPHAS = (1., 2., 4., 8., 16.)
METHODS = ('CAA', 'SSV', 'OPIUM')


def freeze(path, value):
    path = Path(path)
    if path.exists():
        assert read(path) == value, f'Frozen strength identity changed: {path}'
    else:
        dump(path, value)


def configs(alphas=ALPHAS, include_off=True):
    values = []
    for which in ('T', 'S'):
        if include_off:
            values.append(dict(which=which, method='off', seed=42, alpha=0.,
                               control_id=control_id(which, 'off', 42, 0)))
        for method in METHODS:
            for alpha in alphas:
                assert alpha > 0
                values.append(dict(which=which, method=method, seed=42, alpha=float(alpha),
                                   control_id=control_id(which, method, 42, alpha)))
    return values


def prepare(base=BASE, source_base=SOURCE_BASE):
    base, source_base = Path(base).resolve(), Path(source_base).resolve()
    assert base != source_base
    assert (source_base / 'data/manifest.json').exists()
    # Link individual children so new safety25 data can be created in this run.
    (base / 'data').mkdir(parents=True, exist_ok=True)
    for child in (source_base / 'data').iterdir():
        link(base / 'data' / child.name, child)
    return base, source_base


def initialize(model, task, base=BASE, source_base=SOURCE_BASE):
    assert model in MODELS and task in TASKS
    base, source_base = prepare(base, source_base)
    source = source_base / 'models' / model / task
    out = base / 'models' / model / task
    source_protocol = read(source / 'protocol.json')
    for name in ('directions', 'controls', 'tc', 'support.pt'):
        link(out / name, source / name)
    for child in (source / 'data').iterdir():
        link(out / 'data' / child.name, child)
    if (source / 'legacy_library_hashes.json').exists():
        link(out / 'legacy_library_hashes.json', source / 'legacy_library_hashes.json')
    controls = {}
    for branch in ('T', 'S_seed42'):
        path = source / 'directions' / f'{branch}.pt'
        marker = read(path.with_suffix('.complete.json'))
        assert marker['direction_sha256'] == sha(path)
        controls[f'{branch}/CAA'] = dict(path=str(path.resolve()), sha256=sha(path))
        for method in ('SSV', 'OPIUM'):
            path = source / 'controls' / f'{branch}_{method}_seed42/vector.pt'
            marker = read(path.parent / 'complete.json')
            assert marker['vector_sha256'] == sha(path)
            assert marker['backbone_and_TC_frozen'] and marker['no_target_test_inputs']
            controls[f'{branch}/{method}'] = dict(path=str(path.resolve()), sha256=sha(path))
    protocol = {**source_protocol,
        'run_kind': 'frozen-vector strength evaluation',
        'control_retraining': False, 'TC_retraining': False,
        'controls_refitted_this_run': False, 'deployment_alpha': None,
        'deployment_alphas': list(ALPHAS), 'include_fresh_off_baseline': True,
        'source_base': str(source_base), 'source_protocol': str(source / 'protocol.json'),
        'source_protocol_sha256': sha(source / 'protocol.json'),
        'source_control_files': controls,
        'source_fit_configuration': source_protocol['fit'],
        'scoring_extension': 'Also retain full-vocabulary A/B probability mass and greedy token coverage.',
        'strength_policy': 'alpha multiplies the unchanged alpha1 vector; no refitting or radius reselection',
        'physical_comparison': 'Independent original/STR branch normalization remains unchanged; equal alpha is not equal physical norm.'}
    protocol.pop('fit', None)
    freeze(out / 'protocol.json', protocol)
    return out, protocol


class Runtime(legacy.Runtime):
    """Reuse legacy templates, model/controller classes and use() in a new view."""
    def __init__(self, model, task, base=BASE, source_base=SOURCE_BASE):
        self.key, self.task = model, task
        self.base, self.source_base = Path(base).resolve(), Path(source_base).resolve()
        self.out, self.protocol = initialize(model, task, self.base, self.source_base)
        assert 'core' not in sys.modules, 'One model/task per process'
        if model == 'gemma3_4b':
            os.environ['NEUROSEP_V167_OUT'] = str(self.out)
        else:
            os.environ.update(NEUROSEP_V168_OUT=str(self.out), NEUROSEP_V168_MODEL=model)
        sys.path.insert(0, str(MODELS[model]['code']))
        self.core = importlib.import_module('core')
        assert self.core.OUT.resolve() == self.out
        self.core.setup(42)
        self.tokenizer, self.model, _ = self.core.base_load('T')
        self.pair = self.core.Pair(self.model, 1)
        self.pair.tc.requires_grad_(False)
        self.torch = self.core.torch
        self.support = self.torch.load(self.out / 'support.pt', weights_only=True)
        assert self.support.ndim == 1 and len(self.support) == len(self.support.unique()) == 256
        self.tc_hashes = {}
        self.model.eval()
        assert all(not p.requires_grad for p in self.model.parameters())
        self.letters = {k: self.tokenizer.encode(k, add_special_tokens=False) for k in 'AB'}
        assert all(len(ids) == 1 for ids in self.letters.values())
        self.open_paren = self.tokenizer.encode('(', add_special_tokens=False)
        assert len(self.open_paren) == 1
        self.token_audit = []


def load_scaled_control(s, method, alpha, seed=42):
    assert method in ('off',) + METHODS and seed == 42
    assert (method == 'off' and alpha == 0) or (method != 'off' and alpha in ALPHAS)
    # Off also has an explicit branch radius, independent of evaluation order.
    branch = 'T' if s.which == 'T' else f'S_seed{s.seed}'
    direction = s.torch.load(s.out / 'directions' / f'{branch}.pt', weights_only=True)
    s.b = float(direction['b'])
    payload = legacy.load_control(s, method, seed, 0 if method == 'off' else 1)
    base_hash = tensor_sha(s.c.vector) if s.c.vector is not None else None
    if s.c.vector is not None:
        assert s.torch.isfinite(s.c.vector).all()
        s.c.vector = (float(alpha) * s.c.vector).detach()
        norm = float(s.c.norm(s.c.vector).detach())
        assert abs(norm / (float(alpha) * s.b) - 1) < 2e-5
    else:
        norm = 0.
    payload.update(alpha=float(alpha), control_id=control_id(s.which, method, seed, alpha),
        physical_norm=norm, effective_nominal_norm=norm, normalization_radius=s.b,
        source_base=str(s.runtime.source_base),
        source_protocol_sha256=s.protocol['source_protocol_sha256'],
        source_vector_sha256=payload['source_sha256'],
        base_vector_bytes_sha256=base_hash,
        vector_bytes_sha256=tensor_sha(s.c.vector) if s.c.vector is not None else None,
        controls_retrained=False, controls_refitted_this_run=False,
        nominal_norm_note='Decoded vector norm before activation-dependent latent clipping.',
        backbone_and_TC_frozen=True)
    if method != 'off':
        expected = s.protocol['source_control_files'][f'{branch}/{method}']
        assert payload['source_sha256'] == expected['sha256']
    return payload
