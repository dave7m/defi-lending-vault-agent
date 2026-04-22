from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any

IDLE_KEY = "0xidle"
BIPS_DENOMINATOR = 10_000


def compute_turnover_bips(
    previous_weights: dict[str, int],
    current_weights: dict[str, int],
) -> int:
    keys = set(previous_weights.keys()) | set(current_weights.keys())
    return sum(abs(current_weights.get(k, 0) - previous_weights.get(k, 0)) for k in keys)


def compute_weighted_utilization_bips(
    snapshot: dict[str, Any],
    weights: dict[str, int],
) -> float:
    utilization = 0.0

    for market in snapshot["markets"]:
        market_id = market["marketId"].lower()
        market_weight = weights.get(market_id, 0)
        market_utilization = market["utilizationBips"]
        utilization += (market_weight / BIPS_DENOMINATOR) * market_utilization

    return utilization


def compute_idle_weight_bips(weights: dict[str, int]) -> int:
    return weights.get(IDLE_KEY, 0)


def compute_reward(
    snapshot: dict[str, Any],
    current_weights: dict[str, int],
    previous_weights: dict[str, int] | None = None,
) -> dict[str, float]:
    idle_weight = compute_idle_weight_bips(current_weights)
    weighted_utilization = compute_weighted_utilization_bips(snapshot, current_weights)

    turnover_bips = 0
    if previous_weights is not None:
        turnover_bips = compute_turnover_bips(previous_weights, current_weights)

    # Penalties
    idle_penalty = idle_weight / BIPS_DENOMINATOR
    turnover_penalty = turnover_bips / BIPS_DENOMINATOR

    # Penalize utilization above a soft threshold
    risk_threshold = 9000
    risk_excess = max(weighted_utilization - risk_threshold, 0.0)
    risk_penalty = risk_excess / BIPS_DENOMINATOR

    total_reward = -(0.5 * idle_penalty + 0.3 * turnover_penalty + 0.2 * risk_penalty)

    return {
        "reward": total_reward,
        "idle_penalty": idle_penalty,
        "turnover_penalty": turnover_penalty,
        "risk_penalty": risk_penalty,
        "weighted_utilization_bips": weighted_utilization,
        "idle_weight_bips": idle_weight,
        "turnover_bips": turnover_bips,
    }


@dataclass(frozen=True)
class RewardBreakdown:
    reward: Decimal
    earned_yield: Decimal
    gas_cost: Decimal
    turnover_penalty: Decimal
    volatility_penalty: Decimal

    def to_dict(self) -> dict[str, float]:
        return {
            "reward": float(self.reward),
            "earned_yield": float(self.earned_yield),
            "gas_cost": float(self.gas_cost),
            "turnover_penalty": float(self.turnover_penalty),
            "volatility_penalty": float(self.volatility_penalty),
        }


def compute_simulator_reward(
    earned_yield: Decimal,
    gas_cost: Decimal,
    turnover_penalty: Decimal,
    volatility_penalty: Decimal,
) -> RewardBreakdown:
    reward = earned_yield - gas_cost - turnover_penalty - volatility_penalty
    return RewardBreakdown(
        reward=reward,
        earned_yield=earned_yield,
        gas_cost=gas_cost,
        turnover_penalty=turnover_penalty,
        volatility_penalty=volatility_penalty,
    )
