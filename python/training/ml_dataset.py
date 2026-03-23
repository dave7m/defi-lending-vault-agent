from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Any, Sequence

try:
    from .dataset import load_transition_records
    from .normalize import (
        NormalizationStats,
        compute_normalization_stats,
        normalize_vectors,
    )
    from .split import time_split
except ImportError:
    from dataset import load_transition_records
    from normalize import (
        NormalizationStats,
        compute_normalization_stats,
        normalize_vectors,
    )
    from split import time_split


@dataclass
class TransitionDataset:
    states: list[list[float]]
    actions: list[list[float]]
    rewards: list[float]
    next_states: list[list[float]]
    dones: list[float]
    state_stats: NormalizationStats
    timestamps: list[int]


@dataclass
class TransitionDatasetSplits:
    train: TransitionDataset
    validation: TransitionDataset
    test: TransitionDataset


def _coerce_transition_list(transitions: list[dict[str, Any]] | dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(transitions, dict):
        transitions = transitions.get("transitions", [])

    if not isinstance(transitions, list):
        raise ValueError("Transitions must be a list or an object containing a transitions list")

    return transitions


def _validate_vectors(vectors: Sequence[Sequence[float]], label: str) -> None:
    if not vectors:
        raise ValueError(f"{label} vectors cannot be empty")

    dim = len(vectors[0])
    for vec in vectors:
        if len(vec) != dim:
            raise ValueError(f"{label} vectors must have a stable shape")
        for value in vec:
            if not isfinite(float(value)):
                raise ValueError(f"{label} vectors must not contain NaN or infinite values")


def validate_transitions(transitions: list[dict[str, Any]]) -> None:
    if not transitions:
        raise ValueError("No transitions provided")

    states = [list(t["state"]) for t in transitions]
    actions = [list(t["action"]) for t in transitions]
    next_states = [list(t["next_state"]) for t in transitions]

    _validate_vectors(states, "state")
    _validate_vectors(actions, "action")
    _validate_vectors(next_states, "next_state")

    for transition in transitions:
        if not isfinite(float(transition["reward"])):
            raise ValueError("Rewards must not contain NaN or infinite values")
        if not isfinite(float(transition["done"])):
            raise ValueError("Dones must not contain NaN or infinite values")


def build_transition_dataset(
    transitions: list[dict[str, Any]] | dict[str, Any],
    normalize_states: bool = True,
    state_stats: NormalizationStats | None = None,
) -> TransitionDataset:
    transitions = _coerce_transition_list(transitions)
    validate_transitions(transitions)

    states = [list(t["state"]) for t in transitions]
    actions = [list(t["action"]) for t in transitions]
    rewards = [float(t["reward"]) for t in transitions]
    next_states = [list(t["next_state"]) for t in transitions]
    dones = [float(t["done"]) for t in transitions]
    timestamps = [int(t.get("timestamp", 0)) for t in transitions]

    state_stats = state_stats or compute_normalization_stats(states)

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
        timestamps=timestamps,
    )


def chronological_split_transitions(
    transitions: list[dict[str, Any]] | dict[str, Any],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    transition_list = _coerce_transition_list(transitions)
    transition_list = sorted(transition_list, key=lambda transition: int(transition["timestamp"]))
    return time_split(
        transition_list,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )


def build_transition_dataset_splits(
    transitions: list[dict[str, Any]] | dict[str, Any],
    normalize_states: bool = True,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> TransitionDatasetSplits:
    train_transitions, val_transitions, test_transitions = chronological_split_transitions(
        transitions,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    if not train_transitions or not val_transitions or not test_transitions:
        raise ValueError("Chronological split must produce non-empty train, validation, and test sets")

    train_dataset = build_transition_dataset(
        train_transitions,
        normalize_states=normalize_states,
    )
    validation_dataset = build_transition_dataset(
        val_transitions,
        normalize_states=normalize_states,
        state_stats=train_dataset.state_stats,
    )
    test_dataset = build_transition_dataset(
        test_transitions,
        normalize_states=normalize_states,
        state_stats=train_dataset.state_stats,
    )

    return TransitionDatasetSplits(
        train=train_dataset,
        validation=validation_dataset,
        test=test_dataset,
    )


def load_transition_dataset(
    path: str,
    normalize_states: bool = True,
) -> TransitionDataset:
    payload = load_transition_records(path)
    return build_transition_dataset(payload, normalize_states=normalize_states)
