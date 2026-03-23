from __future__ import annotations

"""Policy adapters for simulator-backed training and evaluation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .normalize import NormalizationStats, normalize_vector
from .simulator import _normalize_market_id
from .td3bc import TD3BCAgent
from .transitions import (
    make_equal_weight_policy,
    make_noop_policy,
    state_to_vector,
)
from .types import BIPS_DENOMINATOR, IDLE_KEY, KNOWN_MARKET_IDS, SimulatorState

PolicyFn = Callable[[SimulatorState], Mapping[str, int]]


def _normalize_market_weights(
    weights: Mapping[str, int],
    market_ids: Sequence[str],
) -> dict[str, int]:
    normalized = {market_id: 0 for market_id in market_ids}
    total = 0
    for market_id, weight in weights.items():
        normalized_market_id = _normalize_market_id(market_id)
        if normalized_market_id == IDLE_KEY:
            continue
        if normalized_market_id not in normalized:
            raise ValueError(f"unknown market in policy output: {market_id}")
        normalized[normalized_market_id] = int(weight)
        total += int(weight)
    if total > BIPS_DENOMINATOR:
        raise ValueError("policy output exceeds 10_000 bips")
    return normalized


def _action_vector_to_weights(
    action_vector: Sequence[float],
    market_ids: Sequence[str],
) -> dict[str, int]:
    if len(action_vector) != len(market_ids) + 1:
        raise ValueError("action vector dimension does not match market ids + idle sleeve")

    clipped = [max(float(value), 0.0) for value in action_vector]
    total = sum(clipped)
    if total <= 0:
        return {market_id: 0 for market_id in market_ids}

    normalized = [value / total for value in clipped]
    raw_bips = [int(value * BIPS_DENOMINATOR) for value in normalized]
    remainder = BIPS_DENOMINATOR - sum(raw_bips)
    raw_bips[-1] += remainder

    market_weights = {
        market_id: raw_bips[index]
        for index, market_id in enumerate(market_ids)
    }
    return _normalize_market_weights(market_weights, market_ids)


def make_rule_based_policy(idle_weight_bips: int = 1000) -> PolicyFn:
    allocatable_weight = BIPS_DENOMINATOR - idle_weight_bips

    def policy(state: SimulatorState) -> dict[str, int]:
        if state.total_assets <= 0:
            return {market_id: 0 for market_id in state.market_features}

        scores: dict[str, float] = {}
        for market_id, features in state.market_features.items():
            utilization_penalty = max(features.utilization_bips - 9000, 0) / 1000
            churn_bonus = 1.0 + (
                state.per_market_current_weights_bips[market_id] / BIPS_DENOMINATOR * 0.10
            )
            apy_score = max(features.supply_apy_bips, 0) / 100.0
            scores[market_id] = max(apy_score - utilization_penalty, 0.0) * churn_bonus

        total_score = sum(scores.values())
        if total_score <= 0:
            return {market_id: 0 for market_id in state.market_features}

        target_weights: dict[str, int] = {}
        assigned = 0
        ordered_market_ids = list(state.market_features.keys())
        for index, market_id in enumerate(ordered_market_ids):
            if index == len(ordered_market_ids) - 1:
                target_weights[market_id] = allocatable_weight - assigned
            else:
                weight = int(allocatable_weight * scores[market_id] / total_score)
                target_weights[market_id] = weight
                assigned += weight
        return _normalize_market_weights(target_weights, ordered_market_ids)

    return policy


def build_baseline_policies() -> dict[str, PolicyFn]:
    return {
        "rule_based": make_rule_based_policy(),
        "equal_weight": make_equal_weight_policy(),
        "no_op": make_noop_policy(),
    }


@dataclass(frozen=True)
class TD3BCPolicyAdapter:
    agent: TD3BCAgent
    state_stats: NormalizationStats
    market_ids: list[str]

    def __call__(self, state: SimulatorState) -> dict[str, int]:
        raw_state = state_to_vector(state, self.market_ids)
        normalized_state = normalize_vector(raw_state, self.state_stats)
        state_tensor = torch.tensor([normalized_state], dtype=torch.float32)
        action_vector = self.agent.act(state_tensor)[0].tolist()
        return _action_vector_to_weights(action_vector, self.market_ids)


def load_td3bc_policy(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
) -> TD3BCPolicyAdapter:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    metadata = checkpoint.get("metadata", {})
    state_stats_payload = metadata.get("train_state_stats")
    if not isinstance(state_stats_payload, dict):
        raise ValueError("checkpoint metadata is missing train_state_stats")

    market_ids = metadata.get("market_ids", list(KNOWN_MARKET_IDS))
    state_dim = int(
        metadata.get(
            "state_dim",
            checkpoint["actor"]["net.0.weight"].shape[1],
        )
    )
    action_dim = int(
        metadata.get(
            "action_dim",
            checkpoint["actor"]["net.4.bias"].shape[0],
        )
    )

    agent = TD3BCAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
    )
    agent.load_state_dicts(checkpoint)
    state_stats = NormalizationStats(
        mean=list(state_stats_payload["mean"]),
        std=list(state_stats_payload["std"]),
    )
    return TD3BCPolicyAdapter(
        agent=agent,
        state_stats=state_stats,
        market_ids=[str(market_id).lower() for market_id in market_ids],
    )
