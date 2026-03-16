from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass
class NormalizationStats:
    mean: list[float]
    std: list[float]


def compute_normalization_stats(vectors: Sequence[Sequence[float]]) -> NormalizationStats:
    if not vectors:
        raise ValueError("Cannot compute normalization stats on empty data")

    dim = len(vectors[0])
    n = len(vectors)

    mean = [0.0] * dim
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError("All vectors must have the same dimension")
        for i, value in enumerate(vec):
            mean[i] += value
    mean = [x / n for x in mean]

    var = [0.0] * dim
    for vec in vectors:
        for i, value in enumerate(vec):
            diff = value - mean[i]
            var[i] += diff * diff
    var = [x / n for x in var]

    std = [max(x**0.5, 1e-8) for x in var]

    return NormalizationStats(mean=mean, std=std)


def normalize_vector(vector: Sequence[float], stats: NormalizationStats) -> list[float]:
    if len(vector) != len(stats.mean):
        raise ValueError("Vector dimension does not match normalization stats")

    return [
        (value - stats.mean[i]) / stats.std[i]
        for i, value in enumerate(vector)
    ]


def normalize_vectors(
    vectors: Sequence[Sequence[float]],
    stats: NormalizationStats,
) -> list[list[float]]:
    return [normalize_vector(vec, stats) for vec in vectors]