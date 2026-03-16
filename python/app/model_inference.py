from __future__ import annotations

from pathlib import Path

import torch

from .constants import BIPS_DENOMINATOR, IDLE_KEY
from .schemas import Snapshot
from training.td3bc import Actor


def snapshot_to_feature_vector(snapshot: Snapshot) -> list[float]:
    total_assets = max(int(snapshot.totalAssets), 1)
    gas_price = int(snapshot.gasPriceWei)

    features: list[float] = []

    # Global features
    features.append(float(total_assets))
    features.append(float(gas_price))

    # Per-market features
    for market in snapshot.markets:
        market_id = market.marketId
        current_assets = int(snapshot.perMarketCurrentAssets.get(market_id, "0"))

        current_weight = current_assets / total_assets
        utilization = market.utilizationBips / 10_000
        total_supply = int(market.totalSupplyAssets)
        total_borrow = int(market.totalBorrowAssets)

        features.extend(
            [
                utilization,
                current_weight,
                float(total_supply),
                float(total_borrow),
                market.supplyApyBips / 10_000,
                market.borrowApyBips / 10_000,
            ]
        )

    return features


def action_vector_to_weights(snapshot: Snapshot, action: list[float]) -> dict[str, int]:
    """
    Convert normalized action vector (sums to ~1) into integer bips summing to 10_000.
    Action order:
    [market_1, market_2, ..., idle]
    """
    if len(action) != len(snapshot.markets) + 1:
        raise ValueError("Action dimension does not match number of markets + idle")

    target_weights_bips: dict[str, int] = {}
    assigned = 0

    for i, market in enumerate(snapshot.markets):
        market_id = market.marketId.lower()
        if i < len(snapshot.markets) - 1:
            weight_bips = int(action[i] * BIPS_DENOMINATOR)
            target_weights_bips[market_id] = weight_bips
            assigned += weight_bips
        else:
            # leave final market for later adjustment if needed
            weight_bips = int(action[i] * BIPS_DENOMINATOR)
            target_weights_bips[market_id] = weight_bips
            assigned += weight_bips

    idle_weight = int(action[-1] * BIPS_DENOMINATOR)
    target_weights_bips[IDLE_KEY] = idle_weight

    total = sum(target_weights_bips.values())
    remainder = BIPS_DENOMINATOR - total

    if remainder != 0:
        if snapshot.markets:
            last_market_id = snapshot.markets[-1].marketId.lower()
            target_weights_bips[last_market_id] += remainder
        else:
            target_weights_bips[IDLE_KEY] += remainder

    return target_weights_bips


class TD3BCPolicyInference:
    def __init__(self, model_path: str | Path, state_dim: int, action_dim: int) -> None:
        self.model_path = Path(model_path)
        self.device = torch.device("cpu")
        self.actor = Actor(state_dim=state_dim, action_dim=action_dim).to(self.device)
        self._loaded = False

    def load(self) -> None:
        checkpoint = torch.load(self.model_path, map_location="cpu")
        self.actor.load_state_dict(checkpoint["actor"])
        self.actor.eval()
        self._loaded = True

    def predict_weights(self, snapshot: Snapshot) -> dict[str, int]:
        if not self._loaded:
            self.load()

        state = snapshot_to_feature_vector(snapshot)
        state_tensor = torch.tensor([state], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            action = self.actor(state_tensor).cpu().numpy()[0].tolist()

        return action_vector_to_weights(snapshot, action)