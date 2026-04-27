from __future__ import annotations

import json
from collections import deque
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import pstdev
from typing import Any, Mapping, Sequence

from .dataset import load_gas_price_series_from_market_dataset
from .policy_runtime import compute_weights_from_assets, normalize_market_id, to_decimal, to_int
from .reward import RewardBreakdown, compute_simulator_reward
from .types import (
    BIPS_DENOMINATOR,
    DECIMAL_ZERO,
    HOURS_PER_YEAR,
    IDLE_KEY,
    KNOWN_MARKET_IDS,
    GasModelConfig,
    MarketFeatures,
    MarketTimestep,
    RewardConfig,
    SimulatorState,
    TargetWeightsAction,
)

TOLERANCE = Decimal("1e-12")


def load_market_timeline(
    source: str | Path | dict[str, Any] | list[dict[str, Any]],
    market_ids: Sequence[str] | None = None,
) -> list[MarketTimestep]:
    """
    Loads market timeline and creates a list of MarketTimestep instances.
    :param source: a string, Path, dict, or list of dicts
    :param market_ids: a sequence of Strings
    :return: list[MarketTimestep]
    """
    if isinstance(source, (str, Path)):
        with Path(source).open("r", encoding="utf-8") as handle:
            raw_data = json.load(handle)
    else:
        raw_data = source

    raw_rows: list[dict[str, Any]]
    if isinstance(raw_data, dict):
        raw_rows = raw_data.get("rows", [])
    elif isinstance(raw_data, list):
        raw_rows = raw_data
    else:
        raise TypeError("market timeline source must be a path, dataset dict, or list of rows")

    if not raw_rows:
        raise ValueError("market timeline source does not contain any rows")

    ordered_market_ids = [
        normalize_market_id(market_id) for market_id in (market_ids or KNOWN_MARKET_IDS)
    ]

    timeline: list[MarketTimestep] = []
    for row in raw_rows:
        raw_markets = row.get("markets", {})
        normalized_markets: dict[str, Any]

        if isinstance(raw_markets, dict):
            normalized_markets = {
                normalize_market_id(market_id): payload
                for market_id, payload in raw_markets.items()
            }
        else:
            normalized_markets = {
                normalize_market_id(market["marketId"]): market for market in raw_markets
            }

        features_by_market: dict[str, MarketFeatures] = {}
        for market_id in ordered_market_ids:
            raw_market = normalized_markets.get(market_id)
            if raw_market is None:
                raise ValueError(
                    f"missing market {market_id} at timestamp {row.get('timestamp')}"
                )

            features_by_market[market_id] = MarketFeatures(
                market_id=market_id,
                supply_apy_bips=to_int(raw_market.get("supplyApyBips", 0)),
                borrow_apy_bips=to_int(raw_market.get("borrowApyBips", 0)),
                utilization_bips=to_int(raw_market.get("utilizationBips", 0)),
                total_supply_assets=to_decimal(raw_market.get("totalSupplyAssets", "0")),
                total_borrow_assets=to_decimal(raw_market.get("totalBorrowAssets", "0")),
            )

        timeline.append(
            MarketTimestep(
                timestamp=int(row["timestamp"]),
                markets=features_by_market,
                gas_price_wei=to_decimal(row.get("gas", {}).get("gasPriceWeiP50", "0")),
            )
        )

    timeline.sort(key=lambda row: row.timestamp)
    return timeline


class MarketDrivenVaultSimulator:
    """
    The Simulator is a state transition engine, that does this loop:
    1. Load a timeline of market data
    2. Start with some total assets (e.g. USDC)
    3. Split those assets across markets according to target weights
    4. On each step:
        - compare current allocation to desired allocation
        - rebalance if needed
        - charge gas and turnover penalty
        - accrue one timestep of yield from market APYs
        - move to next timestamp
        - compute a reward
    """
    def __init__(
        self,
        timeline: Sequence[MarketTimestep],
        market_ids: Sequence[str] | None = None,
        initial_total_assets: Decimal | int | float | str = "1000000",
        gas_model: GasModelConfig | None = None,
        reward_config: RewardConfig | None = None,
    ) -> None:
        if len(timeline) < 2:
            raise ValueError("timeline must contain at least two timesteps")

        self.timeline = list(timeline)
        self.market_ids = [
            normalize_market_id(market_id)
            for market_id in (market_ids or list(self.timeline[0].markets.keys()))
        ]
        self.initial_total_assets = to_decimal(initial_total_assets)
        self.gas_model = gas_model or GasModelConfig()
        self.reward_config = reward_config or RewardConfig()
        if self.reward_config.volatility_window_steps <= 0:
            raise ValueError("volatility_window_steps must be positive")
        if self.reward_config.rebalance_materiality_bips < 0:
            raise ValueError("rebalance_materiality_bips must be non-negative")
        self._index = 0
        self._state: SimulatorState | None = None
        self._yield_proxy_history: deque[Decimal] = deque(
            maxlen=int(self.reward_config.volatility_window_steps)
        )

    @classmethod
    def from_json_dataset(
        cls,
        path: str | Path,
        market_ids: Sequence[str] | None = None,
        initial_total_assets: Decimal | int | float | str = "1000000",
        gas_model: GasModelConfig | None = None,
        reward_config: RewardConfig | None = None,
    ) -> "MarketDrivenVaultSimulator":
        resolved_gas_model = gas_model
        if resolved_gas_model is None:
            gas_price_by_timestamp = load_gas_price_series_from_market_dataset(path)
            if gas_price_by_timestamp:
                resolved_gas_model = GasModelConfig(
                    gas_price_by_timestamp=gas_price_by_timestamp
                )

        timeline = load_market_timeline(path, market_ids=market_ids)
        return cls(
            timeline=timeline,
            market_ids=market_ids,
            initial_total_assets=initial_total_assets,
            gas_model=resolved_gas_model,
            reward_config=reward_config,
        )

    @property
    def current_timestamp(self) -> int:
        state = self._require_state()
        return state.timestamp

    @property
    def is_done(self) -> bool:
        return self._index >= len(self.timeline) - 1

    @property
    def state(self) -> SimulatorState:
        return self._require_state()

    def reset(
        self,
        initial_total_assets: Decimal | int | float | str | None = None,
        initial_weights_bips: Mapping[str, int] | TargetWeightsAction | None = None,
        start_index: int = 0,
    ) -> SimulatorState:
        if start_index < 0 or start_index >= len(self.timeline):
            raise IndexError("start_index is outside the timeline bounds")

        total_assets = to_decimal(
            self.initial_total_assets if initial_total_assets is None else initial_total_assets
        )
        if total_assets < DECIMAL_ZERO:
            raise ValueError("initial_total_assets must be non-negative")

        weights = self._normalize_target_weights(initial_weights_bips)
        per_market_assets = {
            market_id: total_assets * Decimal(weights[market_id]) / Decimal(BIPS_DENOMINATOR)
            for market_id in self.market_ids
        }
        idle_assets = total_assets - sum(per_market_assets.values(), start=DECIMAL_ZERO)

        self._index = start_index
        self._yield_proxy_history.clear()
        self._state = self._build_state(
            timestamp=self.timeline[start_index].timestamp,
            total_assets=total_assets,
            idle_assets=idle_assets,
            gas_price_wei=self.timeline[start_index].gas_price_wei,
            per_market_assets=per_market_assets,
            market_features=self.timeline[start_index].markets,
        )
        return self._state

    def get_state_vector(self) -> list[float]:
        state = self._require_state()
        vector = [
            float(state.timestamp),
            float(state.total_assets),
            float(state.idle_assets),
            state.idle_weight_bips / BIPS_DENOMINATOR,
            float(state.gas_price_wei),
        ]

        for market_id in self.market_ids:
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

    def step(
        self,
        action: Mapping[str, int] | TargetWeightsAction,
    ) -> tuple[SimulatorState, float, bool, dict[str, Any]]:
        state = self._require_state()
        if self.is_done:
            raise RuntimeError("cannot step a finished simulator")

        current_row = self.timeline[self._index]
        next_row = self.timeline[self._index + 1]
        target_weights = self._normalize_target_weights(action)
        current_weights = self._current_weights_with_idle(state)
        target_changed = target_weights != current_weights

        target_assets_pre_cost = {
            market_id: state.total_assets
            * Decimal(target_weights[market_id])
            / Decimal(BIPS_DENOMINATOR)
            for market_id in self.market_ids
        }
        target_idle_pre_cost = state.total_assets - sum(
            target_assets_pre_cost.values(), start=DECIMAL_ZERO
        )
        candidate_delta_by_sleeve = {
            market_id: target_assets_pre_cost[market_id] - state.per_market_current_assets[market_id]
            for market_id in self.market_ids
        }
        candidate_delta_by_sleeve[IDLE_KEY] = target_idle_pre_cost - state.idle_assets
        candidate_turnover_assets = (
            sum(abs(delta) for delta in candidate_delta_by_sleeve.values()) / Decimal("2")
        )
        candidate_turnover_bips = self._bips_from_ratio(
            candidate_turnover_assets / state.total_assets
            if state.total_assets > DECIMAL_ZERO
            else DECIMAL_ZERO
        )
        material_reallocation = (
            target_changed
            and candidate_turnover_bips >= self.reward_config.rebalance_materiality_bips
        )
        noop = not material_reallocation

        if not material_reallocation:
            turnover_assets = DECIMAL_ZERO
            turnover_bips = 0
            gas_cost = DECIMAL_ZERO
            turnover_penalty = DECIMAL_ZERO
            transaction_cost = DECIMAL_ZERO
            clipped_transaction_cost = False
            executed_delta_by_sleeve = {
                market_id: DECIMAL_ZERO for market_id in self.market_ids
            }
            executed_delta_by_sleeve[IDLE_KEY] = DECIMAL_ZERO
            rebalanced_assets = dict(state.per_market_current_assets)
            rebalanced_idle_assets = state.idle_assets
            executed_weights = current_weights
        else:
            executed_delta_by_sleeve = dict(candidate_delta_by_sleeve)
            turnover_assets = candidate_turnover_assets
            turnover_bips = candidate_turnover_bips

            gas_cost = self._estimate_gas_cost(current_row.timestamp)
            turnover_penalty = turnover_assets * self.reward_config.turnover_penalty_rate
            transaction_cost = gas_cost + turnover_penalty
            clipped_transaction_cost = transaction_cost > state.total_assets
            if clipped_transaction_cost:
                transaction_cost = state.total_assets

            post_cost_total_assets = state.total_assets - transaction_cost
            rebalanced_assets = {
                market_id: post_cost_total_assets
                * Decimal(target_weights[market_id])
                / Decimal(BIPS_DENOMINATOR)
                for market_id in self.market_ids
            }
            rebalanced_idle_assets = post_cost_total_assets - sum(
                rebalanced_assets.values(), start=DECIMAL_ZERO
            )
            executed_weights = target_weights

        market_returns: dict[str, Decimal] = {}
        next_market_assets: dict[str, Decimal] = {}
        earned_yield = DECIMAL_ZERO

        for market_id in self.market_ids:
            market_features = current_row.markets[market_id]
            # We use hourly historical supply APY as an annualized rate snapshot at time t
            # and approximate the realized accrual over t -> t+1 by prorating it over one hour.
            hourly_return = (
                Decimal(market_features.supply_apy_bips)
                / Decimal(BIPS_DENOMINATOR)
                / Decimal(HOURS_PER_YEAR)
            )
            market_yield = rebalanced_assets[market_id] * hourly_return
            market_returns[market_id] = market_yield
            next_market_assets[market_id] = rebalanced_assets[market_id] + market_yield
            earned_yield += market_yield

        next_total_assets = rebalanced_idle_assets + sum(
            next_market_assets.values(), start=DECIMAL_ZERO
        )
        instantaneous_yield_proxy = self._compute_portfolio_instantaneous_yield_proxy(
            target_weights=executed_weights,
            market_features=current_row.markets,
        )
        self._yield_proxy_history.append(instantaneous_yield_proxy)
        rolling_volatility = self._compute_rolling_volatility()
        volatility_penalty = (
            rolling_volatility * self.reward_config.volatility_penalty_rate
        )
        reward_breakdown = compute_simulator_reward(
            earned_yield=earned_yield,
            gas_cost=gas_cost,
            turnover_penalty=turnover_penalty,
            volatility_penalty=volatility_penalty,
        )
        next_state = self._build_state(
            timestamp=next_row.timestamp,
            total_assets=next_total_assets,
            idle_assets=rebalanced_idle_assets,
            gas_price_wei=next_row.gas_price_wei,
            per_market_assets=next_market_assets,
            market_features=next_row.markets,
        )

        self._index += 1
        self._state = next_state

        info = {
            "timestamp": current_row.timestamp,
            "next_timestamp": next_row.timestamp,
            "target_weights_bips": dict(target_weights),
            "current_weights_bips": dict(current_weights),
            "target_changed": target_changed,
            "material_reallocation": material_reallocation,
            "rebalance_materiality_bips": self.reward_config.rebalance_materiality_bips,
            "candidate_turnover_assets": float(candidate_turnover_assets),
            "candidate_turnover_bips": candidate_turnover_bips,
            "turnover_assets": float(turnover_assets),
            "turnover_bips": turnover_bips,
            "gas_cost": float(gas_cost),
            "turnover_penalty": float(turnover_penalty),
            "portfolio_instantaneous_yield_proxy": float(instantaneous_yield_proxy),
            "rolling_volatility": float(rolling_volatility),
            "volatility_penalty": float(volatility_penalty),
            "transaction_cost": float(transaction_cost),
            "earned_yield": float(earned_yield),
            "reward_breakdown": reward_breakdown.to_dict(),
            "per_market_target_assets": {
                market_id: float(target_assets_pre_cost[market_id])
                for market_id in self.market_ids
            },
            "per_market_inflows": {
                market_id: float(max(executed_delta_by_sleeve[market_id], DECIMAL_ZERO))
                for market_id in self.market_ids
            },
            "per_market_outflows": {
                market_id: float(max(-executed_delta_by_sleeve[market_id], DECIMAL_ZERO))
                for market_id in self.market_ids
            },
            "per_market_earned_yield": {
                market_id: float(market_returns[market_id]) for market_id in self.market_ids
            },
            "clipped_transaction_cost": clipped_transaction_cost,
            "noop": noop,
        }

        return next_state, float(reward_breakdown.reward), self.is_done, info

    def _require_state(self) -> SimulatorState:
        if self._state is None:
            raise RuntimeError("simulator must be reset before use")
        return self._state

    def _normalize_target_weights(
        self,
        action: Mapping[str, int] | TargetWeightsAction | None,
    ) -> dict[str, int]:
        raw_weights: Mapping[str, int]
        if action is None:
            raw_weights = {}
        elif isinstance(action, TargetWeightsAction):
            raw_weights = action.target_weights_bips
        else:
            raw_weights = action

        normalized: dict[str, int] = {market_id: 0 for market_id in self.market_ids}
        total_market_weight = 0

        for market_id, weight in raw_weights.items():
            normalized_market_id = normalize_market_id(market_id)
            if normalized_market_id == IDLE_KEY:
                raise ValueError("idle weight is implicit and must not be provided in targetWeightsBips")
            if normalized_market_id not in normalized:
                raise ValueError(f"unknown market in targetWeightsBips: {market_id}")
            if not isinstance(weight, int):
                raise TypeError("target weights must be integers measured in bips")
            if weight < 0:
                raise ValueError("target weights must be non-negative")

            normalized[normalized_market_id] = weight
            total_market_weight += weight

        if total_market_weight > BIPS_DENOMINATOR:
            raise ValueError("target weights must sum to <= 10_000 bips")

        normalized[IDLE_KEY] = BIPS_DENOMINATOR - total_market_weight
        return normalized

    def _build_state(
        self,
        timestamp: int,
        total_assets: Decimal,
        idle_assets: Decimal,
        gas_price_wei: Decimal,
        per_market_assets: Mapping[str, Decimal],
        market_features: Mapping[str, MarketFeatures],
    ) -> SimulatorState:
        weights = self._weights_from_assets(total_assets, idle_assets, per_market_assets)
        state = SimulatorState(
            timestamp=timestamp,
            total_assets=total_assets,
            idle_assets=idle_assets,
            idle_weight_bips=weights[IDLE_KEY],
            gas_price_wei=to_decimal(gas_price_wei),
            per_market_current_assets={
                market_id: to_decimal(per_market_assets[market_id]) for market_id in self.market_ids
            },
            per_market_current_weights_bips={
                market_id: weights[market_id] for market_id in self.market_ids
            },
            market_features={market_id: market_features[market_id] for market_id in self.market_ids},
        )
        self._assert_invariants(state)
        return state

    def _weights_from_assets(
        self,
        total_assets: Decimal,
        idle_assets: Decimal,
        per_market_assets: Mapping[str, Decimal],
    ) -> dict[str, int]:
        return compute_weights_from_assets(
            total_assets=total_assets,
            idle_assets=idle_assets,
            per_market_assets=per_market_assets,
            market_ids=self.market_ids,
        )

    def _current_weights_with_idle(self, state: SimulatorState) -> dict[str, int]:
        weights = dict(state.per_market_current_weights_bips)
        weights[IDLE_KEY] = state.idle_weight_bips
        return weights

    def _estimate_gas_cost(self, timestamp: int) -> Decimal:
        gas_price = self.gas_model.constant_gas_price_wei
        if self.gas_model.gas_price_by_timestamp is not None:
            gas_price = self.gas_model.gas_price_by_timestamp.get(timestamp, gas_price)

        return (
            Decimal(self.gas_model.rebalance_gas_units)
            * to_decimal(gas_price)
            / to_decimal(self.gas_model.wei_per_asset)
        )

    def _bips_from_ratio(self, ratio: Decimal) -> int:
        return int(
            (ratio * Decimal(BIPS_DENOMINATOR)).to_integral_value(rounding=ROUND_HALF_UP)
        )

    def _compute_portfolio_instantaneous_yield_proxy(
        self,
        *,
        target_weights: Mapping[str, int],
        market_features: Mapping[str, MarketFeatures],
    ) -> Decimal:
        proxy = DECIMAL_ZERO
        for market_id in self.market_ids:
            weight = Decimal(target_weights[market_id]) / Decimal(BIPS_DENOMINATOR)
            supply_apy = (
                Decimal(market_features[market_id].supply_apy_bips)
                / Decimal(BIPS_DENOMINATOR)
            )
            proxy += weight * supply_apy
        return proxy

    def _compute_rolling_volatility(self) -> Decimal:
        if len(self._yield_proxy_history) < 2:
            return DECIMAL_ZERO
        try:
            sigma = pstdev(float(value) for value in self._yield_proxy_history)
        except Exception:
            return DECIMAL_ZERO
        if sigma != sigma or sigma < 0:
            return DECIMAL_ZERO
        return Decimal(str(sigma))

    def _assert_invariants(self, state: SimulatorState) -> None:
        if state.total_assets < -TOLERANCE:
            raise AssertionError("total_assets must not be negative")
        if state.idle_assets < -TOLERANCE:
            raise AssertionError("idle_assets must not be negative")

        for market_id, assets in state.per_market_current_assets.items():
            if assets < -TOLERANCE:
                raise AssertionError(f"negative market balance for {market_id}")

        reconstructed_total = state.idle_assets + sum(
            state.per_market_current_assets.values(), start=DECIMAL_ZERO
        )
        if abs(reconstructed_total - state.total_assets) > TOLERANCE:
            raise AssertionError("portfolio accounting invariant violated")
