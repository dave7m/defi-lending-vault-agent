from __future__ import annotations

from typing import Any, Callable

from baselines import rule_based_policy
from features import extract_action_vector, extract_state_features
from reward import compute_reward

PolicyFn = Callable[[dict[str, Any]], dict[str, int]]

import json
from pathlib import Path


def save_transitions(path: str | Path, transitions: list[dict[str, Any]]) -> None:
    path = Path(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(transitions, f, indent=2)


def build_transitions(
    snapshots: list[dict[str, Any]],
    policy_fn: PolicyFn = rule_based_policy,
) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []

    if len(snapshots) < 2:
        return transitions

    previous_weights: dict[str, int] | None = None

    for i in range(len(snapshots) - 1):
        state_t = snapshots[i]
        state_t1 = snapshots[i + 1]

        action_weights = policy_fn(state_t)
        reward_info = compute_reward(state_t, action_weights, previous_weights)

        transition = {
            "state": extract_state_features(state_t),
            "action": extract_action_vector(state_t, action_weights),
            "reward": reward_info["reward"],
            "next_state": extract_state_features(state_t1),
            "done": 0.0,
            "timestamp": state_t["timestamp"],
        }

        transitions.append(transition)
        previous_weights = action_weights

    if transitions:
        transitions[-1]["done"] = 1.0

    return transitions