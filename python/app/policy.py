from .constants import BIPS_DENOMINATOR, IDLE_KEY
from .schemas import Snapshot


def compute_market_score(utilization_bips: int, current_weight_bips: int) -> float:
    """
    Higher score = more attractive allocation target.

    Heuristic:
    - strongly penalize very high utilization
    - slightly reward already-held positions to reduce churn
    """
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

    # Small churn reduction bonus for markets where the vault already has assets
    churn_bonus = 1.0 + 0.15 * (current_weight_bips / BIPS_DENOMINATOR)

    return base_score * churn_bonus


def compute_target_weights(snapshot: Snapshot) -> dict[str, int]:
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

    markets = snapshot.markets
    for i, market in enumerate(markets):
        market_id = market.marketId.lower()

        if i < len(markets) - 1:
            weight = int(allocatable_weight * scores[market_id] / total_score)
            target_weights_bips[market_id] = weight
            assigned += weight
        else:
            target_weights_bips[market_id] = allocatable_weight - assigned

    target_weights_bips[IDLE_KEY] = idle_weight
    return target_weights_bips