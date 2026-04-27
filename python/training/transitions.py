from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean
from typing import Any, Callable, Mapping, Sequence

try:
    from .simulator import MarketDrivenVaultSimulator
    from .types import (
        BIPS_DENOMINATOR,
        DEFAULT_INITIAL_TOTAL_ASSETS,
        IDLE_KEY,
        KNOWN_MARKET_IDS,
        SimulatorState,
    )
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from simulator import MarketDrivenVaultSimulator
    from types import (
        BIPS_DENOMINATOR,
        DEFAULT_INITIAL_TOTAL_ASSETS,
        IDLE_KEY,
        KNOWN_MARKET_IDS,
        SimulatorState,
    )

BehaviorPolicyFn = Callable[[SimulatorState], dict[str, int]]
STATE_SCHEMA_VERSION = 2
STATE_GAS_FEATURE_NAME = "gas_price_wei"

STATE_FEATURE_GROUP = (
    "current_assets",
    "current_weight",
    "supply_apy",
    "borrow_apy",
    "utilization",
    "total_supply_assets",
    "total_borrow_assets",
)


@dataclass(frozen=True)
class TransitionGenerationResult:
    transitions: list[dict[str, Any]]
    diagnostics: dict[str, Any]
    state_feature_names: list[str]
    action_feature_names: list[str]


def get_state_feature_names(market_ids: Sequence[str]) -> list[str]:
    names = [
        "total_assets",
        "idle_assets",
        "idle_weight",
        STATE_GAS_FEATURE_NAME,
    ]

    for market_id in market_ids:
        for feature_name in STATE_FEATURE_GROUP:
            names.append(f"{market_id}.{feature_name}")

    return names


def get_action_feature_names(market_ids: Sequence[str]) -> list[str]:
    return [*market_ids, IDLE_KEY]


def state_to_vector(
    state: SimulatorState,
    market_ids: Sequence[str] | None = None,
) -> list[float]:
    ordered_market_ids = list(market_ids or state.market_features.keys())

    vector = [
        float(state.total_assets),
        float(state.idle_assets),
        state.idle_weight_bips / BIPS_DENOMINATOR,
        float(state.gas_price_wei),
    ]

    for market_id in ordered_market_ids:
        features = state.market_features[market_id]
        vector.extend(
            [
                float(state.per_market_current_assets[market_id]),
                state.per_market_current_weights_bips[market_id] / BIPS_DENOMINATOR,
                features.supply_apy_bips / BIPS_DENOMINATOR,
                features.borrow_apy_bips / BIPS_DENOMINATOR,
                features.utilization_bips / BIPS_DENOMINATOR,
                float(features.total_supply_assets),
                float(features.total_borrow_assets),
            ]
        )

    return vector


def normalize_market_target_weights(
    target_weights_bips: Mapping[str, int],
    market_ids: Sequence[str],
) -> dict[str, int]:
    normalized = {market_id: 0 for market_id in market_ids}
    total_weight = 0

    for market_id, weight in target_weights_bips.items():
        market_id = market_id.lower()
        if market_id == IDLE_KEY:
            continue
        if market_id not in normalized:
            raise ValueError(f"unknown market in target weights: {market_id}")
        if weight < 0:
            raise ValueError("target weights must be non-negative")
        normalized[market_id] = int(weight)
        total_weight += int(weight)

    if total_weight > BIPS_DENOMINATOR:
        raise ValueError("target weights must sum to <= 10_000 bips")

    return normalized


def normalize_target_weights(
    target_weights_bips: Mapping[str, int],
    market_ids: Sequence[str],
) -> dict[str, int]:
    normalized = normalize_market_target_weights(target_weights_bips, market_ids)
    normalized[IDLE_KEY] = BIPS_DENOMINATOR - sum(normalized.values())
    return normalized


def action_to_vector(
    target_weights_bips: Mapping[str, int],
    market_ids: Sequence[str],
) -> list[float]:
    normalized = normalize_target_weights(target_weights_bips, market_ids)
    return [normalized[market_id] / BIPS_DENOMINATOR for market_id in [*market_ids, IDLE_KEY]]


def make_equal_weight_policy(idle_weight_bips: int = 0) -> BehaviorPolicyFn:
    investable_bips = BIPS_DENOMINATOR - idle_weight_bips

    def policy(state: SimulatorState) -> dict[str, int]:
        market_ids = list(state.market_features.keys())
        if not market_ids:
            return {}

        per_market = investable_bips // len(market_ids)
        weights = {market_id: per_market for market_id in market_ids}
        assigned = per_market * len(market_ids)
        weights[market_ids[-1]] += investable_bips - assigned
        return weights

    return policy


def make_noop_policy() -> BehaviorPolicyFn:
    def policy(state: SimulatorState) -> dict[str, int]:
        return dict(state.per_market_current_weights_bips)

    return policy


def make_yield_chasing_policy(
    threshold_bips: int = 25,
    idle_weight_bips: int = 0,
) -> BehaviorPolicyFn:
    investable_bips = BIPS_DENOMINATOR - idle_weight_bips

    def policy(state: SimulatorState) -> dict[str, int]:
        best_market_id = max(
            state.market_features,
            key=lambda market_id: (
                state.market_features[market_id].supply_apy_bips,
                -state.market_features[market_id].utilization_bips,
                market_id,
            ),
        )
        current_primary_market_id = max(
            state.per_market_current_weights_bips,
            key=lambda market_id: (
                state.per_market_current_weights_bips[market_id],
                state.market_features[market_id].supply_apy_bips,
                market_id,
            ),
        )

        best_supply_apy = state.market_features[best_market_id].supply_apy_bips
        current_supply_apy = state.market_features[current_primary_market_id].supply_apy_bips

        if sum(state.per_market_current_weights_bips.values()) == 0:
            weights = {market_id: 0 for market_id in state.market_features}
            weights[best_market_id] = investable_bips
            return weights

        if (
            current_primary_market_id == best_market_id
            or best_supply_apy - current_supply_apy < threshold_bips
        ):
            return dict(state.per_market_current_weights_bips)

        weights = {market_id: 0 for market_id in state.market_features}
        weights[best_market_id] = investable_bips
        return weights

    return policy


def resolve_behavior_policy(name: str) -> BehaviorPolicyFn:
    normalized = name.strip().lower()
    if normalized == "equal_weight":
        return make_equal_weight_policy()
    if normalized == "yield_chasing":
        return make_yield_chasing_policy()
    if normalized == "no_op":
        return make_noop_policy()
    raise ValueError(f"unsupported behavior policy: {name}")


def resolve_initial_weights(
    market_ids: Sequence[str],
    setup: str = "all_idle",
    custom_weights_bips: Mapping[str, int] | None = None,
    idle_weight_bips: int = 0,
) -> dict[str, int]:
    normalized_setup = setup.strip().lower()

    if normalized_setup == "all_idle":
        return {}

    if normalized_setup == "custom":
        if custom_weights_bips is None:
            raise ValueError("custom initial setup requires custom_weights_bips")
        return normalize_market_target_weights(custom_weights_bips, market_ids)

    if normalized_setup != "equal_weight":
        raise ValueError(f"unsupported initial setup: {setup}")

    investable_bips = BIPS_DENOMINATOR - idle_weight_bips
    per_market = investable_bips // len(market_ids)
    weights = {market_id: per_market for market_id in market_ids}
    weights[market_ids[-1]] += investable_bips - (per_market * len(market_ids))
    return normalize_market_target_weights(weights, market_ids)


def generate_transition_rollout(
    simulator: MarketDrivenVaultSimulator,
    policy_fn: BehaviorPolicyFn,
    initial_total_assets: Decimal | int | float | str | None = None,
    initial_weights_bips: Mapping[str, int] | None = None,
) -> TransitionGenerationResult:
    initial_state = simulator.reset(
        initial_total_assets=initial_total_assets,
        initial_weights_bips=initial_weights_bips,
    )
    market_ids = list(simulator.market_ids)
    transitions: list[dict[str, Any]] = []
    state_feature_names = get_state_feature_names(market_ids)
    action_feature_names = get_action_feature_names(market_ids)

    while not simulator.is_done:
        state = simulator.state
        market_target_weights = normalize_market_target_weights(policy_fn(state), market_ids)
        target_weights = normalize_target_weights(market_target_weights, market_ids)
        next_state, reward, done, info = simulator.step(market_target_weights)

        transitions.append(
            {
                "state": state_to_vector(state, market_ids),
                "action": action_to_vector(target_weights, market_ids),
                "reward": float(reward),
                "next_state": state_to_vector(next_state, market_ids),
                "done": float(done),
                "timestamp": state.timestamp,
                "next_timestamp": next_state.timestamp,
                "target_weights_bips": dict(target_weights),
                "info": info,
            }
        )

    diagnostics = summarize_transitions(
        transitions=transitions,
        state_feature_names=state_feature_names,
        action_feature_names=action_feature_names,
        initial_state=initial_state,
    )
    return TransitionGenerationResult(
        transitions=transitions,
        diagnostics=diagnostics,
        state_feature_names=state_feature_names,
        action_feature_names=action_feature_names,
    )


def build_transitions(
    dataset_path: str | Path,
    policy_fn: BehaviorPolicyFn,
    *,
    market_ids: Sequence[str] | None = None,
    initial_total_assets: Decimal | int | float | str = DEFAULT_INITIAL_TOTAL_ASSETS,
    initial_weights_bips: Mapping[str, int] | None = None,
    gas_model: Any | None = None,
    reward_config: Any | None = None,
) -> list[dict[str, Any]]:
    simulator = MarketDrivenVaultSimulator.from_json_dataset(
        dataset_path,
        market_ids=market_ids or KNOWN_MARKET_IDS,
        initial_total_assets=initial_total_assets,
        gas_model=gas_model,
        reward_config=reward_config,
    )
    return generate_transition_rollout(
        simulator=simulator,
        policy_fn=policy_fn,
        initial_total_assets=initial_total_assets,
        initial_weights_bips=initial_weights_bips,
    ).transitions


def summarize_transitions(
    transitions: Sequence[dict[str, Any]],
    state_feature_names: Sequence[str],
    action_feature_names: Sequence[str],
    initial_state: SimulatorState,
) -> dict[str, Any]:
    if not transitions:
        return {
            "num_transitions": 0,
            "state_dim": len(state_feature_names),
            "action_dim": len(action_feature_names),
            "time_span": {
                "start_timestamp": initial_state.timestamp,
                "end_timestamp": initial_state.timestamp,
            },
        }

    rewards = [float(transition["reward"]) for transition in transitions]
    gas_costs = [float(transition["info"]["gas_cost"]) for transition in transitions]
    turnovers = [float(transition["info"]["turnover_bips"]) for transition in transitions]
    constrained_deallocations = [
        float(transition["info"].get("constrained_deallocation_assets", 0.0))
        for transition in transitions
    ]
    actions = [transition["action"] for transition in transitions]

    action_distribution = {}
    for index, name in enumerate(action_feature_names):
        values = [float(action[index]) for action in actions]
        action_distribution[name] = {
            "mean": mean(values),
            "min": min(values),
            "max": max(values),
        }

    return {
        "num_transitions": len(transitions),
        "state_dim": len(state_feature_names),
        "action_dim": len(action_feature_names),
        "reward_distribution": {
            "mean": mean(rewards),
            "min": min(rewards),
            "max": max(rewards),
        },
        "action_distribution": action_distribution,
        "mean_turnover_bips": mean(turnovers),
        "mean_gas_cost": mean(gas_costs),
        "number_of_liquidity_constrained_steps": sum(
            1 for value in constrained_deallocations if value > 0
        ),
        "total_constrained_deallocation_assets": sum(constrained_deallocations),
        "mean_constrained_deallocation_assets": mean(constrained_deallocations),
        "time_span": {
            "start_timestamp": int(transitions[0]["timestamp"]),
            "end_timestamp": int(transitions[-1]["next_timestamp"]),
        },
    }


def transitions_have_finite_values(transitions: Sequence[dict[str, Any]]) -> bool:
    for transition in transitions:
        for key in ("state", "action", "next_state"):
            for value in transition[key]:
                if not math.isfinite(float(value)):
                    return False
        if not math.isfinite(float(transition["reward"])):
            return False
        if not math.isfinite(float(transition["done"])):
            return False
    return True
