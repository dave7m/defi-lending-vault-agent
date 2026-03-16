from typing import Any

IDLE_KEY = "0xidle"
BIPS_DENOMINATOR = 10_000


def static_allocation_policy(snapshot: dict[str, Any]) -> dict[str, int]:
    market_ids = [m["marketId"].lower() for m in snapshot["markets"]]

    if not market_ids:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    if len(market_ids) == 1:
        return {
            market_ids[0]: 9000,
            IDLE_KEY: 1000,
        }

    return {
        market_ids[0]: 4500,
        market_ids[1]: 4500,
        IDLE_KEY: 1000,
    }


def _compute_market_score(utilization_bips: int, current_weight_bips: int) -> float:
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


def rule_based_policy(snapshot: dict[str, Any]) -> dict[str, int]:
    markets = snapshot["markets"]
    if not markets:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    total_assets = int(snapshot["totalAssets"])
    if total_assets <= 0:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    idle_weight = 1000
    allocatable_weight = BIPS_DENOMINATOR - idle_weight

    scores: dict[str, float] = {}
    per_market_current_assets = snapshot["perMarketCurrentAssets"]

    for market in markets:
        market_id = market["marketId"].lower()
        current_assets = int(per_market_current_assets.get(market["marketId"], "0"))

        current_weight_bips = 0
        if total_assets > 0:
            current_weight_bips = int((current_assets * BIPS_DENOMINATOR) / total_assets)

        scores[market_id] = _compute_market_score(
            utilization_bips=market["utilizationBips"],
            current_weight_bips=current_weight_bips,
        )

    total_score = sum(scores.values())
    if total_score <= 0:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    target_weights_bips: dict[str, int] = {}
    assigned = 0

    for i, market in enumerate(markets):
        market_id = market["marketId"].lower()

        if i < len(markets) - 1:
            weight = int(allocatable_weight * scores[market_id] / total_score)
            target_weights_bips[market_id] = weight
            assigned += weight
        else:
            target_weights_bips[market_id] = allocatable_weight - assigned

    target_weights_bips[IDLE_KEY] = idle_weight
    return target_weights_bips