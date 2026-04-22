from __future__ import annotations

from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from math import isfinite
from typing import Any, Mapping, Sequence

from .types import BIPS_DENOMINATOR, DECIMAL_ZERO, IDLE_KEY, MarketFeatures, SimulatorState


def normalize_market_id(market_id: str) -> str:
    return market_id.lower()


def to_decimal(value: Decimal | int | float | str | None) -> Decimal:
    if isinstance(value, Decimal):
        return value
    if value is None or value == "":
        return DECIMAL_ZERO
    try:
        return Decimal(str(value))
    except InvalidOperation:
        return DECIMAL_ZERO


def to_int(value: Any, default: int = 0) -> int:
    if value is None:
        return default
    return int(value)


def compute_weights_from_assets(
    total_assets: Decimal,
    idle_assets: Decimal,
    per_market_assets: Mapping[str, Decimal],
    market_ids: Sequence[str],
) -> dict[str, int]:
    if total_assets <= DECIMAL_ZERO:
        return {market_id: 0 for market_id in [*market_ids, IDLE_KEY]}

    weights: dict[str, int] = {}
    assigned = 0
    for market_id in market_ids:
        ratio = per_market_assets[market_id] / total_assets
        weight = int(
            (ratio * Decimal(BIPS_DENOMINATOR)).to_integral_value(rounding=ROUND_FLOOR)
        )
        weights[market_id] = weight
        assigned += weight

    idle_ratio = idle_assets / total_assets
    idle_weight = int(
        (idle_ratio * Decimal(BIPS_DENOMINATOR)).to_integral_value(rounding=ROUND_FLOOR)
    )
    assigned += idle_weight
    weights[IDLE_KEY] = idle_weight + max(BIPS_DENOMINATOR - assigned, 0)
    return weights


def action_vector_to_target_weights(
    action_vector: Sequence[float],
    market_ids: Sequence[str],
) -> dict[str, int]:
    expected_dim = len(market_ids) + 1
    if len(action_vector) != expected_dim:
        raise ValueError("action vector dimension does not match market ids + idle sleeve")

    clipped: list[float] = []
    for value in action_vector:
        scalar = float(value)
        if not isfinite(scalar):
            raise ValueError("action vector must not contain NaN or infinite values")
        clipped.append(max(scalar, 0.0))

    total = sum(clipped)
    if total <= 0:
        return {
            **{market_id: 0 for market_id in market_ids},
            IDLE_KEY: BIPS_DENOMINATOR,
        }

    normalized = [value / total for value in clipped]
    raw_bips = [int(value * BIPS_DENOMINATOR) for value in normalized]
    raw_bips[-1] += BIPS_DENOMINATOR - sum(raw_bips)

    target_weights = {
        market_id: raw_bips[index]
        for index, market_id in enumerate(market_ids)
    }
    target_weights[IDLE_KEY] = raw_bips[-1]
    validate_target_weights(target_weights, set(market_ids))
    return target_weights


def build_simulator_state_from_snapshot(
    snapshot: Any,
    market_ids: Sequence[str],
) -> SimulatorState:
    ordered_market_ids = [normalize_market_id(market_id) for market_id in market_ids]
    raw_markets = _read_required(snapshot, "markets")
    raw_assets = _read_required(snapshot, "perMarketCurrentAssets")

    if not isinstance(raw_markets, Sequence) or isinstance(raw_markets, (str, bytes)):
        raise ValueError("snapshot.markets must be a sequence")
    if not isinstance(raw_assets, Mapping):
        raise ValueError("snapshot.perMarketCurrentAssets must be a mapping")

    market_payloads: dict[str, Any] = {}
    for raw_market in raw_markets:
        market_id = normalize_market_id(str(_read_required(raw_market, "marketId")))
        if market_id in market_payloads:
            raise ValueError(f"snapshot contains duplicate market {market_id}")
        market_payloads[market_id] = raw_market

    snapshot_market_ids = set(market_payloads.keys())
    expected_market_ids = set(ordered_market_ids)
    if snapshot_market_ids != expected_market_ids:
        missing = sorted(expected_market_ids - snapshot_market_ids)
        extra = sorted(snapshot_market_ids - expected_market_ids)
        raise ValueError(
            "snapshot markets do not match checkpoint market_ids"
            f" (missing={missing}, extra={extra})"
        )

    normalized_assets = {
        normalize_market_id(str(market_id)): to_decimal(value)
        for market_id, value in raw_assets.items()
    }

    per_market_assets: dict[str, Decimal] = {}
    for market_id in ordered_market_ids:
        if market_id not in normalized_assets:
            raise ValueError(f"snapshot is missing perMarketCurrentAssets for {market_id}")
        assets = normalized_assets[market_id]
        if assets < DECIMAL_ZERO:
            raise ValueError(f"snapshot has negative assets for {market_id}")
        per_market_assets[market_id] = assets

    total_assets = to_decimal(_read_required(snapshot, "totalAssets"))
    if total_assets < DECIMAL_ZERO:
        raise ValueError("snapshot totalAssets must be non-negative")

    invested_assets = sum(per_market_assets.values(), DECIMAL_ZERO)
    idle_assets = total_assets - invested_assets
    if idle_assets < DECIMAL_ZERO:
        raise ValueError("snapshot per-market assets exceed totalAssets")

    market_features: dict[str, MarketFeatures] = {}
    for market_id in ordered_market_ids:
        market = market_payloads[market_id]
        market_features[market_id] = MarketFeatures(
            market_id=market_id,
            supply_apy_bips=to_int(_read_optional(market, "supplyApyBips"), 0),
            borrow_apy_bips=to_int(_read_optional(market, "borrowApyBips"), 0),
            utilization_bips=to_int(_read_optional(market, "utilizationBips"), 0),
            total_supply_assets=to_decimal(_read_optional(market, "totalSupplyAssets")),
            total_borrow_assets=to_decimal(_read_optional(market, "totalBorrowAssets")),
        )

    weights = compute_weights_from_assets(
        total_assets=total_assets,
        idle_assets=idle_assets,
        per_market_assets=per_market_assets,
        market_ids=ordered_market_ids,
    )
    return SimulatorState(
        timestamp=to_int(_read_required(snapshot, "timestamp")),
        total_assets=total_assets,
        idle_assets=idle_assets,
        idle_weight_bips=weights[IDLE_KEY],
        gas_price_wei=to_decimal(_read_optional(snapshot, "gasPriceWei")),
        per_market_current_assets=per_market_assets,
        per_market_current_weights_bips={
            market_id: weights[market_id] for market_id in ordered_market_ids
        },
        market_features=market_features,
    )


def validate_target_weights(
    target_weights_bips: Mapping[str, int],
    valid_market_ids: set[str],
) -> None:
    normalized_valid_market_ids = {normalize_market_id(market_id) for market_id in valid_market_ids}
    allowed_keys = normalized_valid_market_ids | {IDLE_KEY}

    if IDLE_KEY not in target_weights_bips:
        raise ValueError(f"Missing required idle key: {IDLE_KEY}")
    if not target_weights_bips:
        raise ValueError("target weights must not be empty")

    total = 0
    for market_id, weight in target_weights_bips.items():
        normalized_market_id = normalize_market_id(market_id)
        if normalized_market_id not in allowed_keys:
            raise ValueError(f"Invalid market id in target weights: {market_id}")
        if not isinstance(weight, int):
            raise ValueError(f"Weight for {market_id} must be an integer")
        if weight < 0:
            raise ValueError(f"Weight for {market_id} must be non-negative")
        total += weight

    if total != BIPS_DENOMINATOR:
        raise ValueError(
            f"Target weights must sum to {BIPS_DENOMINATOR}, got {total}"
        )


def _read_required(obj: Any, field: str) -> Any:
    value = _read_optional(obj, field)
    if value is None:
        raise ValueError(f"missing required field: {field}")
    return value


def _read_optional(obj: Any, field: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(field)
    return getattr(obj, field, None)
