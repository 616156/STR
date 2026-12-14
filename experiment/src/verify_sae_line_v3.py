"""Read-only final checkpoint replay on the first eight existing development rows."""
import argparse, copy
from pathlib import Path
import torch, yaml
from .run_sae_line_v3 import Experiment, dump
from .sae_adapter import GemmaScopeSAE, file_sha256
from .train_behavior_sae import read


def verify(cfg, out):
    ex = Experiment(cfg, out)
    ex.assert_inputs()
    before = ex.runner.weight_fingerprint()
    original = ex.runner.sae
    rows = ex.base['validation'][:8]
    results = {}
    for name in ['A1', 'A2', 'A3']:
        folder = out / name
        sub = ex.subset()
        sub.load_trainable_state(torch.load(folder / 'weights_step2000.pt', map_location=ex.runner.device, weights_only=True))
        subset_rows = ex.generate(sub, rows)
        saved = read(folder / 'validation_step2000.json')[:8]
        sae_cfg = copy.deepcopy(ex.oldcfg['sae'])
        sae_cfg.update(local_path=str(folder / 'final_full_sae.npz'), sha256=file_sha256(folder / 'final_full_sae.npz'))
        full = GemmaScopeSAE(sae_cfg, ex.runner.device)
        h = ex.parent.evalpool['h'][:64].to(ex.runner.device)
        with torch.no_grad():
            a = sub.delta(h, ex.c)
            b = (ex.c - full.encode_feature(h, cfg['target'])).unsqueeze(-1) * full.W_dec[cfg['target']]
            error = float((a-b).abs().max())
            torch.testing.assert_close(a, b, atol=3e-4, rtol=3e-5)
            off_exact = bool(torch.equal(sub.delta(h, ex.c, u=0), torch.zeros_like(h, dtype=torch.float32)))
        ex.runner.sae = full
        full_rows = ex.generate(None, rows, full=True)
        ex.runner.sae = original
        ex.runner.control = None
        same_saved = sum(a['raw_generated_token_ids'] == b['raw_generated_token_ids'] for a,b in zip(subset_rows,saved))
        same_full = sum(a['raw_generated_token_ids'] == b['raw_generated_token_ids'] for a,b in zip(subset_rows,full_rows))
        assert same_saved == same_full == len(rows) and off_exact
        results[name] = dict(n=len(rows), subset_vs_saved_raw_matches=same_saved, full_vs_subset_raw_matches=same_full, delta_max_abs_error=error, u0_delta_exact_zero_on_64_cached_positions=off_exact)
        dump(folder / 'final_reload_first8.json', full_rows)
        del full, sub
    ex.assert_inputs()
    assert before == ex.runner.weight_fingerprint()
    result = dict(passed=True, arms=results, checkpoint_step=2000, selection_rule='First eight existing development questions, unchanged batch shape and order; not a new test', frozen_original_restored_exact=True, formal_test_accessed=False)
    dump(out / 'final_reload_audit.json', result)
    print(result)

if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',required=True); p.add_argument('--config',default='experiment/configs/sae_line_v3_diagnostics.yaml'); a=p.parse_args()
    verify(yaml.safe_load(Path(a.config).read_text()),Path(a.out))
