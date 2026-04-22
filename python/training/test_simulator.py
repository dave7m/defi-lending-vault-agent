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


def _make_simulator(
    *,
    gas_price_wei: str = "0",
    rebalance_gas_units: int = 300_000,
    turnover_penalty_rate: str = "0",
    drawdown_penalty_rate: str = "0",
) -> MarketDrivenVaultSimulator:
    return MarketDrivenVaultSimulator(
        timeline=_make_timeline(),
        market_ids=KNOWN_MARKET_IDS,
        initial_total_assets="1000",
        gas_model=GasModelConfig(
            rebalance_gas_units=rebalance_gas_units,
            constant_gas_price_wei=Decimal(gas_price_wei),
            wei_per_asset=Decimal("1e18"),
        ),
        reward_config=RewardConfig(
            turnover_penalty_rate=Decimal(turnover_penalty_rate),
            drawdown_penalty_rate=Decimal(drawdown_penalty_rate),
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
            turnover_penalty_rate="0.01",
        )
        costly_simulator.reset()
        _, negative_reward, _, negative_info = costly_simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertGreater(positive_reward, 0)
        self.assertGreater(positive_info["earned_yield"], 0)
        self.assertLess(negative_reward, 0)
        self.assertGreater(negative_info["transaction_cost"], negative_info["earned_yield"])

    def test_portfolio_accounting_invariants_hold_over_multiple_steps(self) -> None:
        simulator = _make_simulator(turnover_penalty_rate="0.001")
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
        simulator_a = _make_simulator(turnover_penalty_rate="0.001")
        simulator_b = _make_simulator(turnover_penalty_rate="0.001")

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
        )

        initial_state = simulator.reset()
        next_state, reward, done, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertLess(initial_state.timestamp, next_state.timestamp)
        self.assertGreaterEqual(reward, 0)
        self.assertFalse(done)
        self.assertEqual(info["target_weights_bips"][KNOWN_MARKET_IDS[0]], 10_000)

    def test_running_peak_initializes_on_reset_and_resets_between_episodes(self) -> None:
        simulator = _make_simulator()

        simulator.reset(initial_total_assets="1000")
        self.assertEqual(simulator._peak_total_assets, Decimal("1000"))

        simulator.step({KNOWN_MARKET_IDS[0]: 10_000})
        self.assertGreater(simulator._peak_total_assets, Decimal("1000"))

        simulator.reset(initial_total_assets="750")
        self.assertEqual(simulator._peak_total_assets, Decimal("750"))

    def test_drawdown_is_zero_when_assets_reach_new_peak(self) -> None:
        simulator = _make_simulator(drawdown_penalty_rate="2")
        simulator.reset(initial_weights_bips={KNOWN_MARKET_IDS[0]: 10_000})

        next_state, reward, _, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertGreater(float(next_state.total_assets), 1000.0)
        self.assertClose(info["drawdown"], 0.0)
        self.assertClose(info["drawdown_penalty"], 0.0)
        self.assertClose(
            reward,
            info["earned_yield"] - info["gas_cost"] - info["turnover_penalty"] - info["drawdown_penalty"],
        )

    def test_drawdown_penalty_equals_coefficient_times_current_drawdown(self) -> None:
        simulator = _make_simulator(
            gas_price_wei="1000000000000000000000",
            rebalance_gas_units=1,
            drawdown_penalty_rate="2",
        )
        simulator.reset(initial_weights_bips={KNOWN_MARKET_IDS[0]: 10_000})

        _, _, _, first_info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})
        self.assertClose(first_info["drawdown"], 0.0)

        next_state, reward, _, second_info = simulator.step({KNOWN_MARKET_IDS[1]: 10_000})

        self.assertGreater(second_info["running_peak_total_assets"], float(next_state.total_assets))
        self.assertGreater(second_info["drawdown"], 0.0)
        self.assertClose(
            second_info["drawdown_penalty"],
            2.0 * second_info["drawdown"],
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        self.assertClose(
            reward,
            second_info["earned_yield"]
            - second_info["gas_cost"]
            - second_info["turnover_penalty"]
            - second_info["drawdown_penalty"],
            rel_tol=1e-9,
            abs_tol=1e-9,
        )
        self.assertIn("drawdown_penalty", second_info["reward_breakdown"])

    def test_transition_generation_reward_breakdown_includes_drawdown_penalty(self) -> None:
        simulator = _make_simulator(drawdown_penalty_rate="1.5")
        simulator.reset()

        _, reward, _, info = simulator.step({KNOWN_MARKET_IDS[0]: 10_000})

        self.assertIn("drawdown_penalty", info)
        self.assertIn("drawdown_penalty", info["reward_breakdown"])
        self.assertClose(
            reward,
            info["reward_breakdown"]["reward"],
            rel_tol=1e-9,
            abs_tol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()
