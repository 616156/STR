"""Standard LoReFT and an explicitly positioned last-prompt-token hook.

Source of the equation and orthogonal parametrization:
https://github.com/stanfordnlp/pyreft/blob/main/pyreft/interventions.py
https://proceedings.neurips.cc/paper_files/paper/2024/file/75008a0fba53bf13b0bb3b7bff986e0e-Paper-Conference.pdf
Local reference inspected: experiment/cache/v9_reference/interventions.py,
class LoreftIntervention. This file has no pyreft/pyvene dependency.

The native intervention (alpha=1) is h + R.T @ (W @ h + b - R @ h).
R has orthonormal rows; R, W, and b are independently trainable. We store
R.T as rotate_layer.weight, matching the official row-vector implementation.
Unlike the upstream example's mixed R/W precision, both maps use float32 by
default; selected LM activations are cast to that precision and the result is
cast back. There is no activation, dropout, protection loss, or tied W/R.

Only the caller freezes the backbone and supplies supervised completion loss.
The hook never changes backbone requires_grad flags or removes other hooks.
For training, disable gradient checkpointing or keep activate(mode='forward')
in scope until backward completes, so checkpoint recomputation is intervened.

CPU checks: CUDA_VISIBLE_DEVICES='' python loreft.py --self-test
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Sequence
import math

import torch
from torch import Tensor, nn


SOURCE_URL = "https://github.com/stanfordnlp/pyreft/blob/main/pyreft/interventions.py"
CHECKPOINT_FORMAT = "standard_loreft_v1"


class _LowRankRotateLayer(nn.Module):
    def __init__(self, embed_dim: int, rank: int, *, dtype, device):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(embed_dim, rank, dtype=dtype, device=device))
        nn.init.orthogonal_(self.weight)


class LoreftIntervention(nn.Module):
    """A standard, independently parameterized rank-r LoReFT intervention.

    Trainable tensor count is 2 * embed_dim * rank + rank. PyTorch's default
    orthogonal parametrization additionally has a non-trainable square base
    buffer. Saving the full state_dict preserves that buffer and the trainable
    original parameter, rather than reconstructing the rotation from R alone.
    alpha=1 is native LoReFT; another alpha is an explicitly scaled variant.
    """

    def __init__(
        self, embed_dim: int, rank: int = 8, *,
        dtype: torch.dtype = torch.float32, device=None,
    ):
        super().__init__()
        if not isinstance(embed_dim, int) or not isinstance(rank, int):
            raise TypeError("embed_dim and rank must be integers")
        if not 1 <= rank <= embed_dim:
            raise ValueError("require 1 <= rank <= embed_dim")
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("keep orthogonal adapter parameters in float32 or float64")
        self.embed_dim, self.rank = embed_dim, rank
        rotate = _LowRankRotateLayer(embed_dim, rank, dtype=dtype, device=device)
        self.rotate_layer = nn.utils.parametrizations.orthogonal(rotate)
        self.learned_source = nn.Linear(embed_dim, rank, bias=True, dtype=dtype, device=device)

    @property
    def R(self) -> Tensor:
        return self.rotate_layer.weight.T

    @property
    def W(self) -> Tensor:
        return self.learned_source.weight

    @property
    def b(self) -> Tensor:
        return self.learned_source.bias

    @property
    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, h: Tensor, *, alpha: float = 1.0) -> Tensor:
        alpha = float(alpha)
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        if h.shape[-1] != self.embed_dim:
            raise ValueError(f"hidden dimension {h.shape[-1]} != {self.embed_dim}")
        if not h.is_floating_point():
            raise TypeError("hidden states must be floating point")
        if alpha == 0:
            return h
        # Explicitly preserve adapter precision even inside Trainer autocast.
        with torch.autocast(device_type=h.device.type, enabled=False):
            x = h.to(dtype=self.W.dtype)
            rotation = self.rotate_layer.weight
            delta = (self.learned_source(x) - x @ rotation) @ rotation.T
            return (x + alpha * delta).to(dtype=h.dtype)

    def save(self, path: str | Path) -> None:
        """Save the adapter only, including the orthogonal parametrization state."""
        torch.save({
            "format": CHECKPOINT_FORMAT,
            "source_url": SOURCE_URL,
            "embed_dim": self.embed_dim,
            "rank": self.rank,
            "dtype": str(self.W.dtype).removeprefix("torch."),
            "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
        }, path)

    @classmethod
    def load(cls, path: str | Path, *, device="cpu") -> "LoreftIntervention":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if payload.get("format") != CHECKPOINT_FORMAT:
            raise ValueError("unsupported LoReFT checkpoint format")
        dtype = {"float32": torch.float32, "float64": torch.float64}.get(payload["dtype"])
        if dtype is None:
            raise ValueError("unsupported LoReFT checkpoint dtype")
        model = cls(payload["embed_dim"], payload["rank"], dtype=dtype, device=device)
        model.load_state_dict(payload["state_dict"], strict=True)
        return model


def _integer_vector(value, *, device=None, name="positions") -> Tensor:
    result = torch.as_tensor(value, device=device)
    if result.ndim != 1 or result.numel() == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array")
    if result.dtype == torch.bool or result.is_floating_point() or result.is_complex():
        raise TypeError(f"{name} must contain integers")
    return result.to(dtype=torch.long)


def _left_padding_mask(attention_mask: Tensor) -> Tensor:
    if attention_mask.ndim != 2 or attention_mask.shape[1] == 0:
        raise ValueError("attention_mask must have shape [batch, sequence]")
    if not torch.all((attention_mask == 0) | (attention_mask == 1)):
        raise ValueError("attention_mask must contain only 0 and 1")
    mask = attention_mask.bool()
    if not torch.all(mask.any(dim=1)):
        raise ValueError("every sequence must contain a non-padding token")
    if torch.any(mask[:, :-1] & ~mask[:, 1:]):
        raise ValueError("expected contiguous tokens with left padding only")
    return mask


def prompt_positions_from_lengths(
    attention_mask: Tensor, prompt_lengths: Sequence[int] | Tensor,
) -> Tensor:
    """Return last prompt indices in a padded prompt+completion batch.

    prompt_lengths counts real prompt tokens, including any chat-template
    assistant prefix. It excludes left padding and all completion tokens.
    Use the same boundary definition for training and every MCQ candidate.
    Candidate rows can have unequal completion lengths and hence unequal
    left padding; repeat their prompt lengths, not their old padded indices.
    """
    mask = _left_padding_mask(attention_mask)
    lengths = _integer_vector(prompt_lengths, device=mask.device, name="prompt_lengths")
    token_counts = mask.sum(dim=1)
    if lengths.numel() != mask.shape[0]:
        raise ValueError("one prompt length is required per batch row")
    if torch.any((lengths < 1) | (lengths > token_counts)):
        raise ValueError("prompt length must be positive and fit the non-padding tokens")
    return mask.shape[1] - token_counts + lengths - 1


def last_prompt_positions(prompt_attention_mask: Tensor) -> Tensor:
    """Return last prompt indices for a prompt-only, left-padded batch."""
    mask = _left_padding_mask(prompt_attention_mask)
    return prompt_positions_from_lengths(mask, mask.sum(dim=1))


def make_completion_labels(
    input_ids: Tensor, attention_mask: Tensor,
    prompt_positions: Sequence[int] | Tensor, *, ignore_index: int = -100,
) -> Tensor:
    """Keep completion tokens only; pass these unshifted labels to a causal LM.

    The model or scoring routine performs the usual logits[:-1]/labels[1:]
    shift. The last prompt hidden state thus predicts the first answer token.
    Each row must contain at least one completion token.
    """
    if input_ids.shape != attention_mask.shape:
        raise ValueError("input_ids and attention_mask shapes differ")
    mask = _left_padding_mask(attention_mask)
    positions = _integer_vector(prompt_positions, device=input_ids.device)
    if positions.numel() != input_ids.shape[0]:
        raise ValueError("one prompt position is required per batch row")
    if torch.any((positions < 0) | (positions >= input_ids.shape[1])):
        raise ValueError("prompt position lies outside the input sequence")
    rows = torch.arange(input_ids.shape[0], device=input_ids.device)
    mask = mask.to(input_ids.device)
    if not torch.all(mask[rows, positions]):
        raise ValueError("last prompt position cannot refer to padding")
    keep = mask & (torch.arange(input_ids.shape[1], device=input_ids.device)[None, :] > positions[:, None])
    if not torch.all(keep.any(dim=1)):
        raise ValueError("every supervised row needs at least one completion token")
    return input_ids.clone().masked_fill(~keep, ignore_index)


class LastPromptTokenHook:
    """Own one residual-block output hook without touching other hooks.

    Usage:
        hook = LastPromptTokenHook(model.model.layers[layer], adapter)
        with hook.activate(positions, mode="forward", alpha=1.0):
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            loss.backward()
        with hook.activate(prompt_positions, mode="generation", alpha=1.0):
            output = model.generate(..., use_cache=True)
        hook.close()

    'forward' applies on every call, including checkpoint recomputation.
    'generation' applies once on prefill and skips later sequence-length-1
    decoding calls. Non-cached repeated full-prefix generation fails closed.
    Create a fresh context for each generate/forward batch; contexts cannot be
    nested. Position arrays must already match expanded/reordered candidate
    batches. Beam search expansion is intentionally not silently broadcast.
    """

    def __init__(self, block: nn.Module, intervention: LoreftIntervention):
        self.intervention = intervention
        self.enabled = False
        self._active = False
        self._closed = False
        self._positions = None
        self._mode = "forward"
        self._alpha = 1.0
        self.calls = 0
        self.applied_calls = 0
        self._handle = block.register_forward_hook(self._hook)

    @contextmanager
    def activate(
        self, prompt_positions: Sequence[int] | Tensor, *,
        mode: str = "forward", alpha: float = 1.0, enabled: bool = True,
    ) -> Iterator["LastPromptTokenHook"]:
        if self._closed:
            raise RuntimeError("hook is closed")
        if self._active:
            raise RuntimeError("nested hook activation is not supported")
        if mode not in ("forward", "generation"):
            raise ValueError("mode must be 'forward' or 'generation'")
        positions = _integer_vector(prompt_positions).detach().clone()
        if torch.any(positions < 0):
            raise ValueError("prompt positions must be nonnegative")
        alpha = float(alpha)
        if not math.isfinite(alpha):
            raise ValueError("alpha must be finite")
        self._positions, self._mode, self._alpha = positions, mode, alpha
        self.calls = self.applied_calls = 0
        self._active = True
        self.enabled = bool(enabled)
        try:
            yield self
        finally:
            self.enabled = False
            self._active = False
            self._positions = None

    def _hook(self, _module, _inputs, output):
        if not self.enabled:
            return output
        hidden = output[0] if isinstance(output, tuple) else output
        if not isinstance(hidden, Tensor) or hidden.ndim != 3:
            raise TypeError("residual block output must be a [batch, sequence, hidden] tensor or tuple")
        if hidden.shape[0] != self._positions.numel():
            raise ValueError("prompt position count differs from batch; expand positions explicitly")
        if self._mode == "generation" and self.calls > 0:
            if hidden.shape[1] != 1:
                raise ValueError("generation mode requires cached, one-token decode after prefill")
            self.calls += 1
            return output
        positions = self._positions.to(device=hidden.device)
        if torch.any(positions >= hidden.shape[1]):
            raise ValueError("prompt position lies outside this forward sequence")
        rows = torch.arange(hidden.shape[0], device=hidden.device)
        adapted = self.intervention(hidden[rows, positions], alpha=self._alpha)
        result = hidden.clone()
        result[rows, positions] = adapted
        self.calls += 1
        self.applied_calls += 1
        return (result, *output[1:]) if isinstance(output, tuple) else result

    def close(self) -> None:
        """Remove only this object's handle; preserve all other registered hooks."""
        if self._active:
            raise RuntimeError("cannot close an active hook context")
        self._handle.remove()
        self._closed = True


def _self_test() -> dict:
    """Small CPU-only checks; no model weights, GPU, or dependency downloads."""
    import tempfile

    torch.manual_seed(20261118)
    torch.set_num_threads(1)
    module = LoreftIntervention(12, 3, dtype=torch.float64, device="cpu")
    h = torch.randn(2, 5, 12, dtype=torch.float64, requires_grad=True)
    reference = h + (h @ module.W.T + module.b - h @ module.R.T) @ module.R
    actual = module(h)
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(module.R @ module.R.T, torch.eye(3, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    assert module.trainable_parameter_count == 2 * 12 * 3 + 3
    assert module.W.data_ptr() != module.rotate_layer.parametrizations.weight.original.data_ptr()
    actual.square().mean().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all()
    for name, param in module.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.norm() > 0, name
    optimizer = torch.optim.SGD(module.parameters(), lr=0.01)
    optimizer.step()
    torch.testing.assert_close(module.R @ module.R.T, torch.eye(3, dtype=torch.float64), rtol=1e-12, atol=1e-12)
    with tempfile.TemporaryDirectory(prefix="loreft_cpu_check_") as tmp:
        filename = Path(tmp) / "adapter.pt"
        module.save(filename)
        restored = LoreftIntervention.load(filename)
        torch.testing.assert_close(module(h.detach()), restored(h.detach()), rtol=0, atol=0)
        for key, value in module.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[key], rtol=0, atol=0)

    # Two candidates per prompt; unequal completion lengths alter left padding.
    ids = torch.tensor([[0, 0, 10, 11, 12, 20], [0, 10, 11, 12, 21, 22],
                        [0, 0, 0, 30, 31, 40], [0, 30, 31, 41, 42, 43]])
    mask = ids.ne(0)
    positions = prompt_positions_from_lengths(mask, [3, 3, 2, 2])
    assert positions.tolist() == [4, 3, 4, 2]
    labels = make_completion_labels(ids, mask, positions)
    assert [row[row != -100].tolist() for row in labels] == [[20], [21, 22], [40], [41, 42, 43]]
    assert (labels[:, 1:] != -100).sum().item() == 7
    assert last_prompt_positions(torch.tensor([[0, 1, 1], [1, 1, 1]])).tolist() == [2, 2]

    class TupleBlock(nn.Module):
        def forward(self, x):
            return x * 1.0, "preserved_auxiliary"

    block = TupleBlock()
    other_calls = []
    other_handle = block.register_forward_hook(lambda *_: other_calls.append(1))
    hook = LastPromptTokenHook(block, module)
    x = torch.randn(4, 6, 12, dtype=torch.float64, requires_grad=True)
    with hook.activate(positions, mode="forward"):
        y, aux = block(x)
        assert aux == "preserved_auxiliary"
        rows = torch.arange(4)
        expected = x.clone()
        expected[rows, positions] = module(x[rows, positions])
        torch.testing.assert_close(y, expected)
        y.square().mean().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert hook.applied_calls == 1
    with hook.activate(positions, enabled=False):
        torch.testing.assert_close(block(x)[0], x, rtol=0, atol=0)
    with hook.activate(positions, alpha=0):
        torch.testing.assert_close(block(x)[0], x, rtol=0, atol=0)
    with hook.activate(positions, mode="generation"):
        torch.testing.assert_close(block(x)[0], expected)
        decode = torch.randn(4, 1, 12, dtype=torch.float64)
        torch.testing.assert_close(block(decode)[0], decode, rtol=0, atol=0)
        torch.testing.assert_close(block(decode)[0], decode, rtol=0, atol=0)
        assert hook.calls == 3 and hook.applied_calls == 1
    try:
        with hook.activate(positions, mode="generation"):
            block(x)
            block(x)
    except ValueError as exc:
        assert "cached" in str(exc)
    else:
        raise AssertionError("non-cached generation was not rejected")
    assert not hook.enabled
    hook.close()
    assert len(block._forward_hooks) == 1
    count_before = len(other_calls)
    torch.testing.assert_close(block(x)[0], x, rtol=0, atol=0)
    assert len(other_calls) == count_before + 1
    other_handle.remove()

    # Native bf16 LM activations keep their dtype while adapter stays fp32.
    fp32 = LoreftIntervention(12, 3)
    bf16_input = torch.randn(2, 12).to(torch.bfloat16)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        bf16_output = fp32(bf16_input)
    assert bf16_output.dtype == torch.bfloat16
    assert torch.isfinite(bf16_output).all()
    return {
        "status": "passed", "device": "cpu", "torch_version": torch.__version__,
        "checks": ["formula", "independent_parameters", "orthogonality_after_update",
                   "input_and_all_parameter_gradients", "exact_save_load",
                   "left_padding_candidate_boundaries_and_labels", "hook_selected_positions",
                   "generation_prefill_only", "reject_non_cached_generation",
                   "disabled_and_alpha_zero_identity", "preserve_other_hooks", "bf16_activation_dtype"],
    }


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if not args.self_test:
        parser.error("use --self-test for the CPU-only small-tensor checks")
    print(json.dumps(_self_test(), ensure_ascii=False, indent=2))
