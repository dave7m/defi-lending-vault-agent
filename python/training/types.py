from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Mapping

BIPS_DENOMINATOR = 10_000
HOURS_PER_YEAR = 365 * 24
IDLE_KEY = "0xidle"
DECIMAL_ZERO = Decimal("0")
DEFAULT_WEI_PER_ASSET = Decimal("1e18")
DEFAULT_ASSET_DECIMALS = 6
DEFAULT_INITIAL_TOTAL_ASSETS = "1000000000000"
DEFAULT_FLAT_REBALANCE_COST_ASSETS = Decimal("10000")

KNOWN_MARKET_IDS = (
    "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137", # yousd-usdc
    "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda", # weth-usdc
    "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836", # cbbtc-usdc
)


@dataclass(frozen=True)
class MarketFeatures:
    market_id: str
    supply_apy_bips: int
    borrow_apy_bips: int
    utilization_bips: int
    total_supply_assets: Decimal
    total_borrow_assets: Decimal


@dataclass(frozen=True)
class MarketTimestep:
    timestamp: int
    markets: dict[str, MarketFeatures]
    gas_price_wei: Decimal = DECIMAL_ZERO


@dataclass(frozen=True)
class TargetWeightsAction:
    target_weights_bips: dict[str, int]


@dataclass(frozen=True)
class GasModelConfig:
    flat_rebalance_cost_assets: Decimal = DEFAULT_FLAT_REBALANCE_COST_ASSETS
    rebalance_gas_units: int = 300_000
    constant_gas_price_wei: Decimal = DECIMAL_ZERO
    gas_price_by_timestamp: Mapping[int, Decimal] | None = None
    wei_per_asset: Decimal = DEFAULT_WEI_PER_ASSET


@dataclass(frozen=True)
class RewardConfig:
    volatility_window_steps: int = 24
    rebalance_materiality_bips: int = 10


@dataclass(frozen=True)
class SimulatorState:
    timestamp: int
    total_assets: Decimal
    idle_assets: Decimal
    idle_weight_bips: int
    gas_price_wei: Decimal
    per_market_current_assets: dict[str, Decimal]
    per_market_current_weights_bips: dict[str, int]
    market_features: dict[str, MarketFeatures]

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "total_assets": float(self.total_assets),
            "idle_assets": float(self.idle_assets),
            "idle_weight_bips": self.idle_weight_bips,
            "gas_price_wei": float(self.gas_price_wei),
            "per_market_current_assets": {
                market_id: float(amount)
                for market_id, amount in self.per_market_current_assets.items()
            },
            "per_market_current_weights_bips": dict(self.per_market_current_weights_bips),
            "market_features": {
                market_id: {
                    "supplyApyBips": features.supply_apy_bips,
                    "borrowApyBips": features.borrow_apy_bips,
                    "utilizationBips": features.utilization_bips,
                    "totalSupplyAssets": float(features.total_supply_assets),
                    "totalBorrowAssets": float(features.total_borrow_assets),
                }
                for market_id, features in self.market_features.items()
            },
        }
