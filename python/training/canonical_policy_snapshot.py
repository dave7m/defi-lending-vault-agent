from __future__ import annotations

"""Map Python simulator state into the canonical TS fixture shape."""

from decimal import Decimal, ROUND_FLOOR
from typing import Any, Mapping, Sequence

from .policy_runtime import normalize_market_id
from .ts_market_metadata import (
    DEFAULT_ADAPTER_ADDRESS,
    DEFAULT_CAPS,
    DEFAULT_CHAIN_ID,
    DEFAULT_GAS_PRICE_WEI,
    DEFAULT_VAULT_ADDRESS,
    get_ts_market_metadata,
)
from .types import SimulatorState


def _decimal_to_uint_string(value: Decimal) -> str:
    integral = value.to_integral_value(rounding=ROUND_FLOOR)
    if integral < 0:
        raise ValueError("canonical snapshot values must be non-negative")
    return str(int(integral))


def build_canonical_policy_snapshot(
    state: SimulatorState,
    *,
    market_ids: Sequence[str] | None = None,
    chain_id: int = DEFAULT_CHAIN_ID,
    vault_address: str = DEFAULT_VAULT_ADDRESS,
    gas_price_wei: str | None = DEFAULT_GAS_PRICE_WEI,
    adapter_address: str = DEFAULT_ADAPTER_ADDRESS,
    default_caps: Mapping[str, str] | None = DEFAULT_CAPS,
) -> dict[str, Any]:
    ordered_market_ids = [
        normalize_market_id(market_id)
        for market_id in (market_ids or list(state.market_features.keys()))
    ]
    market_metadata = get_ts_market_metadata(ordered_market_ids)

    per_market_current_assets: dict[str, str] = {}
    markets: list[dict[str, Any]] = []
    total_assets = _decimal_to_uint_string(state.total_assets)

    for market_id in ordered_market_ids:
        if market_id not in state.per_market_current_assets:
            raise ValueError(f"state is missing per-market assets for {market_id}")
        if market_id not in state.market_features:
            raise ValueError(f"state is missing market features for {market_id}")

        features = state.market_features[market_id]
        metadata = market_metadata[market_id]
        per_market_current_assets[market_id] = _decimal_to_uint_string(
            state.per_market_current_assets[market_id]
        )
        markets.append(
            {
                "marketId": market_id,
                "totalSupplyAssets": _decimal_to_uint_string(features.total_supply_assets),
                "totalBorrowAssets": _decimal_to_uint_string(features.total_borrow_assets),
                "utilizationBips": int(features.utilization_bips),
                "supplyApyBips": int(features.supply_apy_bips),
                "borrowApyBips": int(features.borrow_apy_bips),
                "params": dict(metadata["params"]),
                "caps": dict(metadata["caps"]),
            }
        )

    snapshot: dict[str, Any] = {
        "chainId": int(chain_id),
        "vaultAddress": vault_address,
        "timestamp": int(state.timestamp),
        "totalAssets": total_assets,
        "perMarketCurrentAssets": per_market_current_assets,
        "marketDefaults": {
            "adapterAddress": adapter_address,
        },
        "markets": markets,
    }
    if default_caps is not None:
        snapshot["marketDefaults"]["caps"] = dict(default_caps)
    if gas_price_wei is not None:
        snapshot["gasPriceWei"] = gas_price_wei
    return snapshot
