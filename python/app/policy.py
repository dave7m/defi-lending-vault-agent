from __future__ import annotations

from pathlib import Path

from .constants import BIPS_DENOMINATOR, IDLE_KEY
from .model_inference import TD3BCPolicyInference
from .schemas import Snapshot

_MODEL: TD3BCPolicyInference | None = None


def compute_market_score(utilization_bips: int, current_weight_bips: int) -> float:
    if utilization_bips >= 9900:
        base_score = 0.05
    elif utilization_bips >= 9700:
        base_score = 0.20
    elif utilization_bips >= 9500:
        base_score = 0.40
    elif utilization_bips >= 9000:
        base_score = 0.75
    elif utilization_bips >= 8000:
        base_score = 1.00
    elif utilization_bips >= 6000:
        base_score = 1.10
    else:
        base_score = 1.00

    churn_bonus = 1.0 + 0.15 * (current_weight_bips / BIPS_DENOMINATOR)
    return base_score * churn_bonus


def compute_rule_based_weights(snapshot: Snapshot) -> dict[str, int]:
    if not snapshot.markets:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    total_assets = int(snapshot.totalAssets)
    if total_assets <= 0:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    idle_weight = 1000
    allocatable_weight = BIPS_DENOMINATOR - idle_weight

    scores: dict[str, float] = {}

    for market in snapshot.markets:
        market_id = market.marketId.lower()
        current_assets = int(snapshot.perMarketCurrentAssets.get(market.marketId, "0"))

        current_weight_bips = 0
        if total_assets > 0:
            current_weight_bips = int((current_assets * BIPS_DENOMINATOR) / total_assets)

        scores[market_id] = compute_market_score(
            utilization_bips=market.utilizationBips,
            current_weight_bips=current_weight_bips,
        )

    total_score = sum(scores.values())

    if total_score <= 0:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    target_weights_bips: dict[str, int] = {}
    assigned = 0

    for i, market in enumerate(snapshot.markets):
        market_id = market.marketId.lower()

        if i < len(snapshot.markets) - 1:
            weight = int(allocatable_weight * scores[market_id] / total_score)
            target_weights_bips[market_id] = weight
            assigned += weight
        else:
            target_weights_bips[market_id] = allocatable_weight - assigned

    target_weights_bips[IDLE_KEY] = idle_weight
    return target_weights_bips


def get_td3bc_model(snapshot: Snapshot) -> TD3BCPolicyInference:
    global _MODEL

    if _MODEL is None:
        state_dim = 2 + 6 * len(snapshot.markets)
        action_dim = len(snapshot.markets) + 1
        model_path = Path(__file__).resolve().parent.parent / "data" / "processed" / "td3bc_policy.pt"
        _MODEL = TD3BCPolicyInference(
            model_path=model_path,
            state_dim=state_dim,
            action_dim=action_dim,
        )

    return _MODEL


def compute_target_weights(snapshot: Snapshot) -> dict[str, int]:
    """
    Try RL policy first. Fall back to rule-based policy if model is unavailable or fails.
    """
    try:
        model = get_td3bc_model(snapshot)
        return model.predict_weights(snapshot)
    except Exception:
        return compute_rule_based_weights(snapshot)