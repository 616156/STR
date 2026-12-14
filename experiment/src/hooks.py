from __future__ import annotations

import torch


def apply_single_neuron_intervention(
    activation: torch.Tensor,
    neuron_index: int,
    mode: str,
    value: float | None = None,
    *,
    prompt_length: int | None = None,
    generated_only: bool = True,
) -> torch.Tensor:
    """Modify one gated-MLP intermediate coordinate before down_proj."""
    if activation.ndim < 2:
        raise ValueError("Expected activation shape ending in intermediate dimension")
    if neuron_index < 0 or neuron_index >= activation.shape[-1]:
        raise IndexError(f"neuron_index {neuron_index} outside width {activation.shape[-1]}")

    out = activation.clone()
    if generated_only and prompt_length is not None and out.ndim >= 3:
        start = max(int(prompt_length) - 1, 0)
        start = min(start, out.shape[-2] - 1)
        target = out[..., start:, neuron_index]
    else:
        target = out[..., neuron_index]

    if mode == "zero":
        target.zero_()
    elif mode == "clamp":
        if value is None:
            raise ValueError("Clamp intervention requires a value")
        target.fill_(float(value))
    else:
        raise ValueError(f"Unknown intervention mode: {mode}")
    return out
