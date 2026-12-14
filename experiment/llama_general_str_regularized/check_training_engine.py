"""Bounded engineering check on a TC and synthetic tensors; no benchmark access."""
from pathlib import Path
import argparse
import io
import json
import sys
import time

from train_tc import configure, install_sparse_decoder, canonical_state, tensor_hash, self_check, DEFAULT


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--experiment-root', type=Path, default=DEFAULT)
    p.add_argument('--baseline-gate', type=Path)
    args = p.parse_args()
    core = configure(args)
    core.setup(42)
    torch = core.torch
    started = time.monotonic()
    result = self_check()
    tc = sys.modules['transcoder'].Transcoder()
    # Match base_load(F, trainable=True) exactly before entering phase 2.
    for name in ('w_enc', 'w_dec', 'b_enc', 'b_dec'):
        value = getattr(tc, name)
        delattr(tc, name)
        tc.register_parameter(name, torch.nn.Parameter(value))
    assert sum(p.numel() for p in tc.parameters()) == 1073876992
    support = torch.load(core.OUT / 'support.pt', weights_only=True).cuda()
    x = torch.randn(2, 3, 4096, device='cuda', dtype=torch.bfloat16)
    with torch.no_grad():
        expected_off = tc(x).clone()
        expected_latent = tc.encode(x).clone()
    rows = install_sparse_decoder(tc, support, torch)
    with torch.no_grad():
        assert torch.equal(expected_off, tc(x))
        assert torch.equal(expected_latent, tc.encode(x))
    raw = torch.randn(256, device='cuda')
    b = core.binding()['b']
    opt = torch.optim.AdamW([rows], lr=2e-6, weight_decay=0.)

    def output():
        vector = raw * (b / (raw @ tc.decoder_rows).norm())
        z = tc.encode(x)
        shifted = (z.index_select(-1, support).float() + 2 * vector).to(z.dtype)
        return tc.decode(z.index_copy(-1, support, shifted)), vector

    value, vector = output()
    loss = (value.float() - expected_off.float()).square().mean()
    loss.backward()
    assert rows.grad is not None and torch.isfinite(rows.grad).all() and float(rows.grad.norm()) > 0
    assert all(not p.requires_grad and p.grad is None for name, p in tc.named_parameters() if name != 'decoder_rows')
    result['native_support_gradient_norm'] = float(rows.grad.norm())
    torch.nn.utils.clip_grad_norm_([rows], 1.)
    opt.step()
    with torch.no_grad():
        updated, vector = output()
        assert abs(float((vector @ rows).norm()) - b) < 1e-5
        assert torch.equal(expected_latent, tc.encode(x))
    exported = canonical_state(tc, torch)
    assert set(exported) == {'w_enc', 'w_dec', 'b_enc', 'b_dec', 'threshold'}
    exported_decoder = exported['w_dec'].cuda()
    with torch.no_grad():
        z = tc.encode(x)
        z = z.index_copy(-1, support, (z.index_select(-1, support).float() + 2 * vector).to(z.dtype))
        reference = z.to(tc.native_dtype) @ exported_decoder.to(tc.native_dtype) + tc.b_dec.to(tc.native_dtype)
        assert torch.equal(updated, reference), float((updated-reference).abs().max())
        assert torch.equal(exported_decoder.index_select(0, support), rows)
        block_equal = True
        for start in range(0, len(exported_decoder), 4096):
            mask = torch.ones(min(4096, len(exported_decoder)-start), device='cuda', dtype=torch.bool)
            local = support[(support >= start) & (support < start + len(mask))] - start
            mask[local] = False
            block_equal = block_equal and torch.equal(exported_decoder[start:start+len(mask)][mask], tc.decoder_base[start:start+len(mask)][mask])
        assert block_equal
    buffer = io.BytesIO()
    torch.save(dict(rows=rows.detach().cpu(), optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), buffer)
    def step():
        opt.zero_grad(set_to_none=True)
        y, _ = output()
        target = torch.randn_like(y)
        (y.float()-target.float()).square().mean().backward()
        torch.nn.utils.clip_grad_norm_([rows], 1.)
        opt.step()
    step()
    endpoint = rows.detach().clone()
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True, map_location='cpu')
    with torch.no_grad():
        rows.copy_(saved['rows'].cuda())
    opt.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['cpu_rng']); torch.cuda.set_rng_state(saved['cuda_rng'])
    step()
    assert torch.equal(rows, endpoint)
    result.update(passed=True, GPU_engineering_only=True, no_benchmark_data_read=True,
                  native_full_TC_parameter_count=1073876992, phase2_trainable_parameters=1048576,
                  zero_update_off_forward_bitwise_exact=True, encoder_topk_unchanged=True,
                  merged_native_decoder_export_bitwise_exact=True, all_other_decoder_rows_bitwise_exact=True,
                  differentiable_CAA_normalization_finite=True, native_optimizer_RNG_resume_exact=True,
                  script_sha256=core.sha(__file__), training_source_sha256=core.sha(Path(__file__).with_name('train_tc.py')),
                  training_spec_sha256=core.sha(Path(__file__).with_name('training_spec.json')),
                  seconds=time.monotonic()-started, peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    core.dump(args.experiment_root / 'audits/training_engine_check.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
