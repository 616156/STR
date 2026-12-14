"""Frozen, genuine residual SAE assets for the three original STR backbones.

Gemma Scope 2 uses lower-case w_enc/w_dec; FAST uses SAE-Lens upper-case
W_enc/W_dec. Both selected releases use JumpReLU without input b_dec
subtraction. Released coordinates are preserved, including decoder norms.
This module does not install hooks, reconstruct the backbone, or run a model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSETS = ROOT / 'experiment/outputs/reviewer_sae_baselines_20261111/assets.json'


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


class FrozenSAE(torch.nn.Module):
    def __init__(self, model_key: str, device: str | torch.device = 'cpu',
                 assets_path: str | Path = DEFAULT_ASSETS, *, verify_hash: bool = True):
        super().__init__()
        registry = json.loads(Path(assets_path).read_text())
        if not registry.get('complete') or not registry.get('checks_passed'):
            raise ValueError('SAE asset registry is incomplete or unverified')
        asset = registry['models'][model_key]
        self.asset = asset
        self.model_key = model_key
        self.model_id = asset['model_id']
        self.layer = int(asset['layer'])
        self.site = asset['site']
        self.width = self.d_sae = int(asset['width'])
        self.d_in = int(asset['d_in'])
        self.apply_b_dec_to_input = bool(asset['apply_b_dec_to_input'])
        if not asset['genuinely_sae'] or self.site != 'resid_post':
            raise ValueError('A matching residual SAE is required, not a transcoder')
        if asset['architecture'] != 'jumprelu' or self.apply_b_dec_to_input:
            raise ValueError('Unsupported encoder convention')
        for key in ['weights', 'config']:
            item = asset[key]
            path = Path(item['path'])
            if path.stat().st_size != item['size_bytes']:
                raise ValueError(f'SAE {key} size changed: {path}')
            if verify_hash and sha256(path) != item['sha256']:
                raise ValueError(f'SAE {key} hash changed: {path}')
        cfg = json.loads(Path(asset['config']['path']).read_text())
        if asset['tensor_key_style'] == 'lowercase':
            expected_hook = f'model.layers.{self.layer}.output'
            if not (cfg['type'] == 'sae' and cfg['model_name'] == self.model_id and
                    cfg['hf_hook_point_in'] == cfg['hf_hook_point_out'] == expected_hook and
                    cfg['affine_connection'] is False and cfg['architecture'] == 'jump_relu'):
                raise ValueError('Gemma SAE identity/site mismatch')
            keys = {'W_enc': 'w_enc', 'W_dec': 'w_dec', 'b_enc': 'b_enc',
                    'b_dec': 'b_dec', 'threshold': 'threshold'}
        elif asset['tensor_key_style'] == 'uppercase':
            if not (cfg['model_name'] == self.model_id and cfg['hook_layer'] == self.layer and
                    cfg['hook_name'] == f'blocks.{self.layer}.hook_resid_post' and
                    cfg['architecture'] == 'jumprelu' and
                    cfg['normalize_activations'] == 'none' and cfg['apply_b_dec_to_input'] is False):
                raise ValueError('FAST SAE identity/site mismatch')
            keys = {k: k for k in ['W_enc', 'W_dec', 'b_enc', 'b_dec', 'threshold']}
        else:
            raise ValueError('Unknown tensor convention')
        weights = load_file(asset['weights']['path'], device=str(device))
        if set(weights) != set(keys.values()):
            raise ValueError('Unexpected SAE tensor keys; refusing silent extra scaling')
        for name, source in keys.items():
            tensor = weights[source]
            if tensor.dtype != torch.float32:
                raise ValueError('Expected released FP32 weights')
            self.register_buffer(name, tensor)
        expected = {'W_enc': (self.d_in, self.width), 'W_dec': (self.width, self.d_in),
                    'b_enc': (self.width,), 'b_dec': (self.d_in,), 'threshold': (self.width,)}
        for key, shape in expected.items():
            if tuple(getattr(self, key).shape) != shape:
                raise ValueError(f'SAE shape mismatch: {key}')
        self.requires_grad_(False)
        self.eval()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.d_in:
            raise ValueError('Input hidden dimension does not match SAE')
        pre = x.float() @ self.W_enc + self.b_enc
        return torch.where(pre > self.threshold, torch.relu(pre), torch.zeros_like(pre))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.shape[-1] != self.width:
            raise ValueError('Latent dimension does not match SAE')
        return z.float() @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))

    def decoder_rows(self, indices, unit_norm: bool = False) -> torch.Tensor:
        """Return released rows, or unit rows without mutating the decoder."""
        ids = torch.as_tensor(indices, dtype=torch.long, device=self.W_dec.device)
        if ids.ndim != 1 or bool((ids < 0).any()) or bool((ids >= self.width).any()):
            raise ValueError('Decoder indices must be a valid 1D index list')
        rows = self.W_dec.index_select(0, ids)
        if unit_norm:
            norms = rows.norm(dim=-1, keepdim=True)
            if not bool(torch.isfinite(norms).all()) or bool((norms <= 1e-12).any()):
                raise ValueError('Cannot normalize zero/nonfinite decoder rows')
            rows = rows / norms
        return rows

    def sample_decoder_indices(self, n: int, seed: int = 42) -> torch.Tensor:
        """Uniform CPU-seeded sample without replacement; no activation selection."""
        if not 0 < n <= self.width:
            raise ValueError('Sample size must be between 1 and SAE width')
        generator = torch.Generator(device='cpu').manual_seed(seed)
        return torch.randperm(self.width, generator=generator, device='cpu')[:n]

    def sample_unit_decoder(self, n: int, seed: int = 42):
        ids = self.sample_decoder_indices(n, seed)
        return ids, self.decoder_rows(ids, unit_norm=True)


def load_sae(model_key: str, device: str | torch.device = 'cpu',
             assets_path: str | Path = DEFAULT_ASSETS, *, verify_hash: bool = True) -> FrozenSAE:
    return FrozenSAE(model_key, device, assets_path, verify_hash=verify_hash)
