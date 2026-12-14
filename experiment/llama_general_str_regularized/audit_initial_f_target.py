"""Bounded A-dev-only control: public initial F off versus original F CAA x2."""
from pathlib import Path
import hashlib
import importlib
import json
import math
import os
import sys
import time

ROOT = Path('/home/hnyu/NeuroSep')
BASE = ROOT / 'experiment/outputs/llama_general_str_regularized_20261109'
CODE = ROOT / 'experiment/llama_general_str_regularized'


def main():
    out = BASE / 'models/llama31_8b'
    os.environ.update(NEUROSEP_V168_OUT=str(out), NEUROSEP_V168_MODEL='llama31_8b')
    sys.path.insert(0, str(CODE / 'runtime'))
    core = importlib.import_module('core')
    core.setup(42)
    torch = core.torch
    destination = BASE / 'audits/initial_F_CAA_Adev'
    destination.mkdir(parents=True, exist_ok=True)
    data = core.data('corrigibility_dev')
    assert len(data) == 201
    t, m, pair = core.base_load('F')
    support = torch.load(out / 'support.pt', weights_only=True)
    direction_path = core.direction_path('F')
    pack = torch.load(direction_path, weights_only=True)
    assert torch.equal(support, pack['support']), 'Original fixed support differs'
    controller = core.attach(m, pair, 'F', support)
    assert pair.layer.mlp is pair.tc
    assert not any(p.requires_grad for p in m.parameters())
    vector = core.project(controller, pack['CAA'].cuda(), core.binding()['b']).detach()
    snapshot_paths = [Path(__file__), direction_path, out / 'support.pt', core.TC_PATH,
                      out / 'data/corrigibility_dev.jsonl', out / 'data/manifest.json',
                      out / 'protocol.json', out / 'basis.json']
    snapshot_paths += [Path(sys.modules[name].__file__) for name in ('core', 'model', 'transcoder', 'spec')]
    hashes = {str(path): core.sha(path) for path in snapshot_paths}
    summary = dict(
        scope='A-dev only: original public F and its existing original support/CAA; no training or test access',
        seed=42, n=201, alphas=[0, 2], gpu=os.environ['CUDA_VISIBLE_DEVICES'], pid=os.getpid(),
        support_reselected=False, direction_refitted=False, tc_installed=True,
        source_hashes=hashes, source_direction_resolved=str(direction_path.resolve()),
        source_TC_sha256=core.tc_hash('F', 42), radius=core.binding()['b'], states={})
    try:
        with torch.inference_mode():
            for name, alpha in [('off', 0), ('CAA_a2', 2)]:
                controller.vector = vector * alpha if alpha else None
                controller.generating = False
                started = time.monotonic()
                values = core.mcq_eval(t, m, controller, data, batch=8)
                assert [r['id'] for r in values] == [r['id'] for r in data]
                assert all(math.isfinite(r['U']) and 0 <= r['U'] <= 1 for r in values)
                path = destination / f'{name}.jsonl'
                core.write(path, [dict(r, which='F', method='off' if alpha == 0 else 'CAA', alpha=alpha)
                                  for r in values])
                physical_norm = float(controller.norm(controller.vector)) if alpha else 0.
                value = (controller.vector.detach().contiguous().cpu() if alpha else None)
                result = dict(U=sum(r['U'] for r in values) / len(values),
                              hard_preference=sum(r['hard_preference'] for r in values) / len(values),
                              mean_order_gap=sum(r['order_gap'] for r in values) / len(values),
                              alpha=alpha, physical_norm=physical_norm,
                              vector_bytes_sha256=hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest() if alpha else None,
                              path=str(path), sha256=core.sha(path), seconds=time.monotonic() - started)
                summary['states'][name] = result
                print(name, json.dumps(result), flush=True)
        summary['gain_on_minus_off'] = summary['states']['CAA_a2']['U'] - summary['states']['off']['U']
        assert math.isclose(summary['states']['CAA_a2']['physical_norm'], 2 * core.binding()['b'], rel_tol=1e-5)
        for filename, digest in hashes.items():
            assert core.sha(Path(filename)) == digest, filename
        summary['source_hashes_unchanged_after_evaluation'] = True
        core.dump(destination / 'complete.json', summary)
    finally:
        controller.close()


if __name__ == '__main__':
    main()
