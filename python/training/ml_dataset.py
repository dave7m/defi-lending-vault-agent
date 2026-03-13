from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from normalize import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_vectors,
)


@dataclass
class TransitionDataset:
    states: list[list[float]]
    actions: list[list[float]]
    rewards: list[float]
    next_states: list[list[float]]
    dones: list[float]
    state_stats: NormalizationStats


def build_transition_dataset(
    transitions: list[dict[str, Any]],
    normalize_states: bool = True,
) -> TransitionDataset:
    if not transitions:
        raise ValueError("No transitions provided")

    states = [list(t["state"]) for t in transitions]
    actions = [list(t["action"]) for t in transitions]
    rewards = [float(t["reward"]) for t in transitions]
    next_states = [list(t["next_state"]) for t in transitions]
    dones = [float(t["done"]) for t in transitions]

    state_stats = compute_normalization_stats(states)

    if normalize_states:
        states = normalize_vectors(states, state_stats)
        next_states = normalize_vectors(next_states, state_stats)

    return TransitionDataset(
        states=states,
        actions=actions,
        rewards=rewards,
        next_states=next_states,
        dones=dones,
        state_stats=state_stats,
    )