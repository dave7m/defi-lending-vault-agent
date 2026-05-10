from __future__ import annotations

import math
import sys
import unittest
from decimal import Decimal
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.simulator import MarketDrivenVaultSimulator, load_market_timeline
from training.types import GasModelConfig, KNOWN_MARKET_IDS, RewardConfig


def _make_row(
    timestamp: int,
    supply_apys: tuple[int, int, int] = (0, 0, 0),
    borrow_apys: tuple[int, int, int] = (0, 0, 0),
    utilizations: tuple[int, int, int] = (7000, 7500, 8000),
) -> dict:
    markets = {}
    for index, market_id in enumerate(KNOWN_MARKET_IDS):
        markets[market_id] = {
            "supplyApyBips": supply_apys[index],
            "borrowApyBips": borrow_apys[index],
            "utilizationBips": utilizations[index],
            "totalSupplyAssets": str(1_000_000 + index * 10_000),
            "totalBorrowAssets": str(700_000 + index * 5_000),
        }

    return {
        "timestamp": timestamp,
        "markets": markets,
    }


def _make_timeline() -> list:
    dataset = {
        "chainId": 8453,
        "window": {
            "startTimestamp": 1_700_000_000,
            "endTimestamp": 1_700_007_200,
            "interval": "HOUR",
        },
        "rows": [
            _make_row(1_700_000_000, supply_apys=(8760, 4380, 0)),
            _make_row(1_700_003_600, supply_apys=(4380, 2190, 0)),
            _make_row(1_700_007_200, supply_apys=(2190, 0, 0)),
        ],
    }
    return load_market_timeline(dataset, market_ids=KNOWN_MARKET_IDS)


def _make_low_liquidity_exit_timeline() -> list:
    rows = []
    for timestamp in (1_700_000_000, 1_700_003_600):
        rows.append(
            {
                "timestamp": timestamp,
                "markets": {
                    KNOWN_MARKET_IDS[0]: {
                        "supplyApyBips": 0,
                        "borrowApyBips": 0,
                        "utilizationBips": 9500,
                        "totalSupplyAssets": "1000",
                        "totalBorrowAssets": "950",
                    },
                    KNOWN_MARKET_IDS[1]: {
                        "supplyApyBips": 0,
                        "borrowApyBips": 0,
                        "utilizationBips": 5000,
                        "totalSupplyAssets": "1000",
                        "totalBorrowAssets": "500",
                    },
                    KNOWN_MARKET_IDS[2]: {
                        "supplyApyBips": 0,
                        "borrowApyBips": 0,
                        "utilizationBips": 5000,
                        "totalSupplyAssets": "1000",
                        "totalBorrowAssets": "500",
                    },
                },
            }
        )
    return load_market_timeline({"rows": rows}, market_ids=KNOWN_MARKET_IDS)


def _make_simulator(
    *,
    gas_price_wei: str = "0",
    rebalance_gas_units: int = 300_000,
    flat_rebalance_cost_assets: str = "0",
    volatility_window_steps: int = 24,
    rebalance_materiality_bips: int = 10,
) -> MarketDrivenVaultSimulator:
    return MarketDrivenVaultSimulator(
        timeline=_make_timeline(),
        market_ids=KNOWN_MARKET_IDS,
        initial_total_assets="1000",
        gas_model=GasModelConfig(
            flat_rebalance_cost_assets=Decimal(flat_rebalance_cost_assets),
            rebalance_gas_units=rebalance_gas_units,
            constant_gas_price_wei=Decimal(gas_price_wei),
            wei_per_asset=Decimal("1e18"),
        ),
        reward_config=RewardConfig(
            volatility_window_steps=volatility_window_steps,
            rebalance_materiality_bips=rebalance_materiality_bips,
        ),
    )


class MarketDrivenVaultSimulatorTest(unittest.TestCase):
    def assertClose(self, actual: float, expected: float, rel_tol: float = 1e-9, abs_tol: float = 1e-9) -> None:
        self.assertTrue(
            math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol),
            msg=f"{actual!r} != {expected!r}",
        )

    def assertAccountingInvariants(self, state) -> None:
        per_market_total = sum(state.per_market_current_assets.values(), start=Decimal("0"))
        self.assertGreaterEqual(state.total_assets, 0)
        self.assertGreaterEqual(state.idle_assets, 0)
        self.assertGreaterEqual(per_market_total, 0)
        self.assertClose(
            float(per_market_total + state.idle_assets),
            float(state.total_assets),
            abs_tol=1e-9,
        )
        self.assertTrue(all(asset >= 0 for asset in state.per_market_current_assets.values()))

    def test_noop_action_has_zero_turnover_and_zero_gas_cost(self) -> None:
        simulator = _make_simulator()
        state = simulator.reset(
            initial_weights_bips={
                KNOWN_MARKET_IDS[0]: 6_000,
                KNOWN_MARKET_IDS[1]: 3_000,
            }
        )

        next_state, reward, done, info = simulator.step(state.per_market_current_weights_bips)

        self.assertFalse(done)
        self.assertTrue(info["noop"])
        self.assertFalse(info["target_changed"])
        self.assertFalse(info["material_reallocation"])
        self.assertClose(info["turnover_assets"], 0.0)
        self.assertClose(info["gas_cost"], 0.0)
        self.assertClose(reward, 0.075)
        self.assertClose(float(next_state.total_assets), 1000.075)
        self.assertAccountingInvariants(next_state)

    def test_equal_weight_rebalance_allocates_across_markets(self) -> None:
        simulator = _make_simulator()
        simulator.reset()

        next_state, reward, done, info = simulator.step(
            {
                KNOWN_MARKET_IDS[0]: 3_333,
                KNOWN_MARKET_IDS[1]: 3_333,
                KNOWN_MARKET_IDS[2]: 3_334,
            }
        )

        self.assertFalse(done)
        self.assertTrue(info["target_changed"])
        self.assertTrue(info["material_reallocation"])
        self.assertClose(reward, 0.049995, rel_tol=1e-6)
        self.assertClose(info["turnover_assets"], 1000.0)
        self.assertClose(float(next_state.idle_assets), 0.0)
        self.assertClose(
            float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[0]]),
            333.3 * 1.0001,
            rel_tol=1e-6,
        )
        self.assertClose(
            float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[1]]),
            333.3 * 1.00005,
            rel_tol=1e-6,
        )
        self.assertClose(
            float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[2]]),
            333.4,
            rel_tol=1e-6,
        )
        self.assertAccountingInvariants(next_state)

    def test_below_materiality_target_change_is_execution_noop_without_gas(self) -> None:
        simulator = _make_simulator(
            gas_price_wei="1000000000000",
            flat_rebalance_cost_assets="10",
        )
        simulator.reset()
        equal_weight = {
            KNOWN_MARKET_IDS[0]: 3_333,
            KNOWN_MARKET_IDS[1]: 3_333,
            KNOWN_MARKET_IDS[2]: 3_334,
        }

        _, _, _, first_info = simulator.step(equal_weight)
        _, _, _, second_info = simulator.step(equal_weight)

        self.assertTrue(first_info["material_reallocation"])
        self.assertClose(first_info["gas_cost"], 10.0)
        self.assertTrue(second_info["target_changed"])
        self.assertFalse(second_info["material_reallocation"])
        self.assertTrue(second_info["noop"])
        self.assertGreaterEqual(second_info["candidate_turnover_bips"], 0)
        self.assertLess(second_info["candidate_turnover_bips"], 10)
        self.assertEqual(second_info["turnover_bips"], 0)
        self.assertClose(second_info["gas_cost"], 0.0)
        self.assertClose(second_info["transaction_cost"], 0.0)
        self.assertTrue(all(value == 0.0 for value in second_info["per_market_inflows"].values()))
        self.assertTrue(all(value == 0.0 for value in second_info["per_market_outflows"].values()))

    def test_default_flat_gas_cost_is_charged_once_per_material_rebalance(self) -> None:
        simulator = MarketDrivenVaultSimulator(
            timeline=_make_timeline(),
            market_ids=KNOWN_MARKET_IDS,
            initial_total_assets="1000000",
            gas_model=GasModelConfig(
                constant_gas_price_wei=Decimal("999999999999"),
                gas_price_by_timestamp={1_700_000_000: Decimal("1")},
            ),
        )
        simulator.reset()

        _, reward, _, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertTrue(info["material_reallocation"])
        self.assertClose(info["gas_cost"], 10_000.0)
        self.assertClose(info["transaction_cost"], 10_000.0)
        self.assertClose(reward, info["earned_yield"] - 10_000.0)

    def test_partial_idle_allocation_leaves_residual_idle_assets(self) -> None:
        simulator = _make_simulator()
        simulator.reset()

        next_state, _, _, info = simulator.step(
            {
                KNOWN_MARKET_IDS[0]: 2_000,
                KNOWN_MARKET_IDS[1]: 3_000,
            }
        )

        self.assertEqual(info["target_weights_bips"]["0xidle"], 5_000)
        self.assertClose(float(next_state.idle_assets), 500.0)
        self.assertClose(
            float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[0]]),
            200.02,
        )
        self.assertClose(
            float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[1]]),
            300.015,
        )
        self.assertAccountingInvariants(next_state)

    def test_deallocation_is_capped_by_available_market_liquidity(self) -> None:
        simulator = MarketDrivenVaultSimulator(
            timeline=_make_low_liquidity_exit_timeline(),
            market_ids=KNOWN_MARKET_IDS,
            initial_total_assets="1000",
            gas_model=GasModelConfig(flat_rebalance_cost_assets=Decimal("0")),
        )
        simulator.reset(initial_weights_bips={KNOWN_MARKET_IDS[0]: 10_000})

        next_state, _, _, info = simulator.step({KNOWN_MARKET_IDS[1]: 10_000})

        self.assertTrue(info["material_reallocation"])
        self.assertClose(info["desired_deallocation_assets"], 1000.0)
        self.assertClose(info["available_liquidity_assets"], 50.0)
        self.assertClose(info["executed_deallocation_assets"], 50.0)
        self.assertClose(info["constrained_deallocation_assets"], 950.0)
        self.assertClose(info["per_market_outflows"][KNOWN_MARKET_IDS[0]], 50.0)
        self.assertClose(info["per_market_inflows"][KNOWN_MARKET_IDS[1]], 50.0)
        self.assertClose(float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[0]]), 950.0)
        self.assertClose(float(next_state.per_market_current_assets[KNOWN_MARKET_IDS[1]]), 50.0)
        self.assertAccountingInvariants(next_state)

    def test_invalid_weight_sum_is_rejected(self) -> None:
        simulator = _make_simulator()
        simulator.reset()

        with self.assertRaisesRegex(ValueError, "sum to <= 10_000 bips"):
            simulator.step(
                {
                    KNOWN_MARKET_IDS[0]: 6_000,
                    KNOWN_MARKET_IDS[1]: 5_000,
                }
            )

    def test_reward_sign_sanity_for_positive_yield_and_costly_rebalance(self) -> None:
        yield_simulator = _make_simulator()
        yield_simulator.reset(initial_weights_bips={KNOWN_MARKET_IDS[0]: 10_000})
        _, positive_reward, _, positive_info = yield_simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        costly_simulator = _make_simulator(
            gas_price_wei="1000000000000",
            rebalance_gas_units=500_000,
            flat_rebalance_cost_assets="500",
        )
        costly_simulator.reset()
        _, negative_reward, _, negative_info = costly_simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertGreater(positive_reward, 0)
        self.assertGreater(positive_info["earned_yield"], 0)
        self.assertLess(negative_reward, 0)
        self.assertGreater(negative_info["transaction_cost"], negative_info["earned_yield"])
        self.assertNotIn("turnover_penalty", negative_info)

    def test_portfolio_accounting_invariants_hold_over_multiple_steps(self) -> None:
        simulator = _make_simulator()
        state = simulator.reset()
        self.assertAccountingInvariants(state)

        actions = [
            {KNOWN_MARKET_IDS[0]: 6_000, KNOWN_MARKET_IDS[1]: 4_000},
            {KNOWN_MARKET_IDS[1]: 5_000, KNOWN_MARKET_IDS[2]: 5_000},
        ]

        for action in actions:
            state, _, _, _ = simulator.step(action)
            self.assertAccountingInvariants(state)

    def test_deterministic_behavior_under_same_inputs(self) -> None:
        simulator_a = _make_simulator()
        simulator_b = _make_simulator()

        state_a = simulator_a.reset()
        state_b = simulator_b.reset()

        self.assertEqual(state_a.to_dict(), state_b.to_dict())

        actions = [
            {KNOWN_MARKET_IDS[0]: 5_000, KNOWN_MARKET_IDS[1]: 5_000},
            {KNOWN_MARKET_IDS[2]: 8_000},
        ]

        for action in actions:
            next_a, reward_a, done_a, info_a = simulator_a.step(action)
            next_b, reward_b, done_b, info_b = simulator_b.step(action)

            self.assertClose(reward_a, reward_b, rel_tol=1e-12)
            self.assertEqual(done_a, done_b)
            self.assertEqual(next_a.to_dict(), next_b.to_dict())
            self.assertEqual(info_a, info_b)

    def test_historical_dataset_can_be_loaded_and_stepped(self) -> None:
        dataset_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "morpho_market_dataset.json"
        simulator = MarketDrivenVaultSimulator.from_json_dataset(
            dataset_path,
            market_ids=KNOWN_MARKET_IDS,
            initial_total_assets="1000",
            gas_model=GasModelConfig(flat_rebalance_cost_assets=Decimal("0")),
        )

        initial_state = simulator.reset()
        next_state, reward, done, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertLess(initial_state.timestamp, next_state.timestamp)
        self.assertGreaterEqual(reward, 0)
        self.assertFalse(done)
        self.assertEqual(info["target_weights_bips"][KNOWN_MARKET_IDS[0]], 10_000)

    def test_volatility_history_initializes_on_reset_and_resets_between_episodes(self) -> None:
        simulator = _make_simulator(volatility_window_steps=3)

        simulator.reset(initial_total_assets="1000")
        self.assertEqual(list(simulator._yield_proxy_history), [])

        simulator.step({KNOWN_MARKET_IDS[0]: 10_000})
        self.assertEqual(len(simulator._yield_proxy_history), 1)

        simulator.reset(initial_total_assets="750")
        self.assertEqual(list(simulator._yield_proxy_history), [])

    def test_volatility_is_diagnostic_only_with_fewer_than_two_observations(self) -> None:
        simulator = _make_simulator(volatility_window_steps=3)
        simulator.reset(initial_weights_bips={KNOWN_MARKET_IDS[0]: 10_000})

        _, reward, _, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertClose(info["portfolio_instantaneous_yield_proxy"], 0.876)
        self.assertClose(info["rolling_volatility"], 0.0)
        self.assertNotIn("volatility_penalty", info)
        self.assertClose(
            reward,
            info["earned_yield"] - info["gas_cost"],
        )

    def test_portfolio_instantaneous_yield_proxy_uses_current_weights_and_supply_apys(self) -> None:
        simulator = _make_simulator(volatility_window_steps=4)
        simulator.reset()

        _, _, _, info = simulator.step(
            {
                KNOWN_MARKET_IDS[0]: 5_000,
                KNOWN_MARKET_IDS[1]: 5_000,
            }
        )

        expected_proxy = 0.5 * 0.876 + 0.5 * 0.438
        self.assertClose(info["portfolio_instantaneous_yield_proxy"], expected_proxy)

    def test_rolling_volatility_is_diagnostic_and_does_not_affect_reward(self) -> None:
        simulator = _make_simulator(volatility_window_steps=2)
        simulator.reset()

        _, _, _, first_info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})
        _, reward, _, second_info = simulator.step({KNOWN_MARKET_IDS[1]: 10_000})

        first_proxy = first_info["portfolio_instantaneous_yield_proxy"]
        second_proxy = second_info["portfolio_instantaneous_yield_proxy"]
        expected_sigma = math.sqrt(((first_proxy - second_proxy) ** 2) / 4.0)

        self.assertClose(second_info["rolling_volatility"], expected_sigma, rel_tol=1e-9, abs_tol=1e-9)
        self.assertNotIn("volatility_penalty", second_info)
        self.assertClose(
            reward,
            second_info["earned_yield"] - second_info["gas_cost"],
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        self.assertNotIn("volatility_penalty", second_info["reward_breakdown"])
        self.assertNotIn("turnover_penalty", second_info["reward_breakdown"])

    def test_transition_generation_reward_breakdown_excludes_penalties(self) -> None:
        simulator = _make_simulator(volatility_window_steps=3)
        simulator.reset()

        _, reward, _, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertIn("rolling_volatility", info)
        self.assertNotIn("volatility_penalty", info)
        self.assertNotIn("volatility_penalty", info["reward_breakdown"])
        self.assertNotIn("turnover_penalty", info["reward_breakdown"])
        self.assertClose(
            reward,
            info["reward_breakdown"]["reward"],
            rel_tol=1e-9,
            abs_tol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()
