from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Candidate:
    layer: int
    neuron: int
    candidate_type: str
    r_score: float
    json_mean: float
    plain_mean: float
    pooled_std: float
    q10: float
    q25: float
    median: float
    q75: float
    q90: float


def rank_candidates(
    json_acts: np.ndarray,
    plain_acts: np.ndarray,
    layer: int,
    *,
    top_k: int,
    random_controls: int,
    high_activation_controls: int,
    seed: int,
) -> list[Candidate]:
    if json_acts.shape != plain_acts.shape:
        raise ValueError("JSON and plain activations must have the same shape")
    rng = np.random.default_rng(seed)
    json_mean = json_acts.mean(axis=0)
    plain_mean = plain_acts.mean(axis=0)
    pooled = np.concatenate([json_acts, plain_acts], axis=0)
    pooled_std = pooled.std(axis=0)
    r = (json_mean - plain_mean) / (pooled_std + 1e-6)

    selected: list[Candidate] = []
    seen: set[int] = set()

    def make(neuron: int, kind: str) -> Candidate:
        qs = np.quantile(json_acts[:, neuron], [0.10, 0.25, 0.50, 0.75, 0.90])
        return Candidate(
            layer=layer,
            neuron=int(neuron),
            candidate_type=kind,
            r_score=float(r[neuron]),
            json_mean=float(json_mean[neuron]),
            plain_mean=float(plain_mean[neuron]),
            pooled_std=float(pooled_std[neuron]),
            q10=float(qs[0]),
            q25=float(qs[1]),
            median=float(qs[2]),
            q75=float(qs[3]),
            q90=float(qs[4]),
        )

    for neuron in np.argsort(-np.abs(r))[:top_k]:
        selected.append(make(int(neuron), "top_abs_r"))
        seen.add(int(neuron))

    all_neurons = np.arange(json_acts.shape[1])
    available = np.array([n for n in all_neurons if int(n) not in seen])
    if len(available) > 0 and random_controls > 0:
        for neuron in rng.choice(available, size=min(random_controls, len(available)), replace=False):
            selected.append(make(int(neuron), "random"))
            seen.add(int(neuron))

    low_diff_mask = np.abs(r) <= np.median(np.abs(r))
    low_diff = np.array([n for n in all_neurons[low_diff_mask] if int(n) not in seen])
    if len(low_diff) > 0 and high_activation_controls > 0:
        ordered = low_diff[np.argsort(-np.abs(json_mean[low_diff]))]
        for neuron in ordered[:high_activation_controls]:
            selected.append(make(int(neuron), "high_activation_low_diff"))
            seen.add(int(neuron))

    return selected


def candidate_to_dict(candidate: Candidate) -> dict[str, Any]:
    return asdict(candidate)


def intervention_value(candidate: Candidate, mode: str) -> float | None:
    if mode == "zero":
        return None
    if mode == "median":
        return candidate.median
    if mode == "q75":
        return candidate.q75 if candidate.r_score >= 0 else candidate.q25
    if mode == "q90":
        return candidate.q90 if candidate.r_score >= 0 else candidate.q10
    if mode == "up_1std":
        return candidate.json_mean + candidate.pooled_std
    if mode == "up_2std":
        return candidate.json_mean + 2.0 * candidate.pooled_std
    if mode == "up_4std":
        return candidate.json_mean + 4.0 * candidate.pooled_std
    if mode == "directional_1std":
        sign = 1.0 if candidate.r_score >= 0 else -1.0
        return candidate.json_mean + sign * candidate.pooled_std
    if mode == "directional_2std":
        sign = 1.0 if candidate.r_score >= 0 else -1.0
        return candidate.json_mean + 2.0 * sign * candidate.pooled_std
    if mode == "directional_4std":
        sign = 1.0 if candidate.r_score >= 0 else -1.0
        return candidate.json_mean + 4.0 * sign * candidate.pooled_std
    raise ValueError(f"Unknown intervention mode: {mode}")
