from __future__ import annotations

from typing import Any


def extract_state_features(snapshot: dict[str, Any]) -> list[float]:
    total_assets = max(int(snapshot["totalAssets"]), 1)
    gas_price = int(snapshot.get("gasPriceWei", "0"))

    features: list[float] = []

    # Global features
    features.append(total_assets)
    features.append(gas_price)

    # Per-market features
    for market in snapshot["markets"]:
        market_id = market["marketId"]
        current_assets = int(snapshot["perMarketCurrentAssets"].get(market_id, "0"))

        current_weight = current_assets / total_assets
        utilization = market["utilizationBips"] / 10_000
        total_supply = int(market["totalSupplyAssets"])
        total_borrow = int(market["totalBorrowAssets"])

        features.extend([
            utilization,
            current_weight,
            total_supply,
            total_borrow,
            market.get("supplyApyBips", 0) / 10_000,
            market.get("borrowApyBips", 0) / 10_000,
        ])

    return features

IDLE_KEY = "0xidle"


def extract_action_vector(
    snapshot: dict[str, Any],
    weights: dict[str, int],
) -> list[float]:
    action: list[float] = []

    for market in snapshot["markets"]:
        market_id = market["marketId"].lower()
        action.append(weights.get(market_id, 0) / 10_000)

    action.append(weights.get(IDLE_KEY, 0) / 10_000)
    return action