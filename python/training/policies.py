from __future__ import annotations

"""Policy adapters for simulator-backed training and evaluation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch

from .normalize import NormalizationStats, normalize_vector
from .policy_runtime import (
    action_vector_to_target_weights,
    build_simulator_state_from_snapshot,
    normalize_market_id,
    validate_target_weights,
)
from .td3bc import TD3BCAgent
from .transitions import (
    STATE_SCHEMA_VERSION,
    get_action_feature_names,
    get_state_feature_names,
    make_equal_weight_policy,
    make_noop_policy,
    state_to_vector,
)
from .types import BIPS_DENOMINATOR, IDLE_KEY, SimulatorState

PolicyFn = Callable[[SimulatorState], Mapping[str, int]]


def _normalize_market_weights(
    weights: Mapping[str, int],
    market_ids: Sequence[str],
) -> dict[str, int]:
    normalized = {market_id: 0 for market_id in market_ids}
    total = 0
    for market_id, weight in weights.items():
        normalized_market_id = normalize_market_id(market_id)
        if normalized_market_id == IDLE_KEY:
            continue
        if normalized_market_id not in normalized:
            raise ValueError(f"unknown market in policy output: {market_id}")
        normalized[normalized_market_id] = int(weight)
        total += int(weight)
    if total > BIPS_DENOMINATOR:
        raise ValueError("policy output exceeds 10_000 bips")
    return normalized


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
    state_dim: int
    action_dim: int
    state_feature_names: list[str]
    action_feature_names: list[str]
    initial_total_assets: str | None = None

    def __call__(self, state: SimulatorState) -> dict[str, int]:
        target_weights = self.predict_target_weights_for_state(state)
        return {market_id: target_weights[market_id] for market_id in self.market_ids}

    def predict_target_weights(self, snapshot: Any) -> dict[str, int]:
        state = build_simulator_state_from_snapshot(snapshot, self.market_ids)
        return self.predict_target_weights_for_state(state)

    def predict_target_weights_for_state(self, state: SimulatorState) -> dict[str, int]:
        raw_state = state_to_vector(state, self.market_ids)
        if len(raw_state) != self.state_dim:
            raise ValueError(
                f"state vector dimension mismatch: expected {self.state_dim}, got {len(raw_state)}"
            )
        normalized_state = normalize_vector(raw_state, self.state_stats)
        state_tensor = torch.tensor([normalized_state], dtype=torch.float32)
        action_vector = self.agent.act(state_tensor)[0].tolist()
        if len(action_vector) != self.action_dim:
            raise ValueError(
                f"action vector dimension mismatch: expected {self.action_dim}, got {len(action_vector)}"
            )
        target_weights = action_vector_to_target_weights(action_vector, self.market_ids)
        validate_target_weights(target_weights, set(self.market_ids))
        return target_weights


def _require_checkpoint_metadata(
    checkpoint: Mapping[str, Any],
) -> tuple[NormalizationStats, list[str], int, int, list[str], list[str], str | None]:
    metadata = checkpoint.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata is missing or malformed")

    state_stats_payload = metadata.get("train_state_stats")
    if not isinstance(state_stats_payload, dict):
        raise ValueError("checkpoint metadata is missing train_state_stats")

    state_dim = metadata.get("state_dim")
    action_dim = metadata.get("action_dim")
    state_schema_version = metadata.get("state_schema_version")
    if not isinstance(state_dim, int) or state_dim <= 0:
        raise ValueError("checkpoint metadata is missing a valid state_dim")
    if not isinstance(action_dim, int) or action_dim <= 0:
        raise ValueError("checkpoint metadata is missing a valid action_dim")
    if state_schema_version != STATE_SCHEMA_VERSION:
        raise ValueError(
            "checkpoint metadata has an incompatible state schema version; "
            "retrain or reload a gas-aware checkpoint generated by the current pipeline"
        )

    market_ids_payload = metadata.get("market_ids")
    if not isinstance(market_ids_payload, Sequence) or isinstance(market_ids_payload, (str, bytes)):
        raise ValueError("checkpoint metadata is missing market_ids")
    market_ids = [normalize_market_id(str(market_id)) for market_id in market_ids_payload]
    if len(market_ids) != action_dim - 1:
        raise ValueError("checkpoint market_ids length must equal action_dim - 1")
    if len(set(market_ids)) != len(market_ids):
        raise ValueError("checkpoint market_ids must be unique")

    mean = state_stats_payload.get("mean")
    std = state_stats_payload.get("std")
    if not isinstance(mean, Sequence) or not isinstance(std, Sequence):
        raise ValueError("checkpoint train_state_stats must contain mean and std sequences")
    if len(mean) != state_dim or len(std) != state_dim:
        raise ValueError("checkpoint normalization stats do not match state_dim")
    if any(float(value) <= 0 for value in std):
        raise ValueError("checkpoint normalization std values must be positive")
    state_stats = NormalizationStats(
        mean=[float(value) for value in mean],
        std=[float(value) for value in std],
    )

    state_feature_names_payload = metadata.get("state_feature_names", [])
    action_feature_names_payload = metadata.get("action_feature_names", [])
    state_feature_names = [str(name) for name in state_feature_names_payload]
    action_feature_names = [str(name) for name in action_feature_names_payload]
    if not state_feature_names:
        raise ValueError("checkpoint metadata is missing state_feature_names")
    if not action_feature_names:
        raise ValueError("checkpoint metadata is missing action_feature_names")
    if len(state_feature_names) != state_dim:
        raise ValueError("checkpoint state_feature_names length does not match state_dim")
    if len(action_feature_names) != action_dim:
        raise ValueError("checkpoint action_feature_names length does not match action_dim")
    expected_state_feature_names = get_state_feature_names(market_ids)
    expected_action_feature_names = get_action_feature_names(market_ids)
    if state_feature_names != expected_state_feature_names:
        raise ValueError(
            "checkpoint state_feature_names are incompatible with the current gas-aware state layout"
        )
    if action_feature_names != expected_action_feature_names:
        raise ValueError("checkpoint action_feature_names are incompatible with the current action layout")

    initial_total_assets = metadata.get("initial_total_assets")

    return (
        state_stats,
        market_ids,
        state_dim,
        action_dim,
        state_feature_names,
        action_feature_names,
        str(initial_total_assets) if initial_total_assets is not None else None,
    )


def load_td3bc_policy(
    checkpoint_path: str | Path,
    *,
    device: str = "cpu",
) -> TD3BCPolicyAdapter:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    (
        state_stats,
        market_ids,
        state_dim,
        action_dim,
        state_feature_names,
        action_feature_names,
        initial_total_assets,
    ) = _require_checkpoint_metadata(checkpoint)

    if state_dim != checkpoint["actor"]["net.0.weight"].shape[1]:
        raise ValueError("checkpoint actor input dimension does not match metadata state_dim")
    if action_dim != checkpoint["actor"]["net.4.bias"].shape[0]:
        raise ValueError("checkpoint actor output dimension does not match metadata action_dim")

    agent = TD3BCAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        device=device,
    )
    agent.load_state_dicts(checkpoint)
    return TD3BCPolicyAdapter(
        agent=agent,
        state_stats=state_stats,
        market_ids=market_ids,
        state_dim=state_dim,
        action_dim=action_dim,
        state_feature_names=state_feature_names,
        action_feature_names=action_feature_names,
        initial_total_assets=initial_total_assets,
    )
