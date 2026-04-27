from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.backtest import compare_policies
from training.external_policies import (
    TsRulePolicyAdapter,
    TsStaticPolicyAdapter,
    build_external_baseline_policies,
)
from training.policies import build_baseline_policies
from training.simulator import MarketDrivenVaultSimulator, load_market_timeline
from training.types import BIPS_DENOMINATOR, KNOWN_MARKET_IDS


class ExternalPoliciesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_path = (
            Path(__file__).resolve().parents[1] / "data" / "raw" / "morpho_market_dataset.json"
        )

    def _build_short_simulator_factory(self):
        timeline = load_market_timeline(self.dataset_path, market_ids=KNOWN_MARKET_IDS)
        short_timeline = timeline[:4]

        def factory():
            return MarketDrivenVaultSimulator(
                timeline=short_timeline,
                market_ids=KNOWN_MARKET_IDS,
                initial_total_assets="1000",
            )

        return factory

    def test_ts_static_adapter_returns_valid_policy_weights(self) -> None:
        simulator = self._build_short_simulator_factory()()
        simulator.reset(initial_total_assets="1000")
        adapter = TsStaticPolicyAdapter(strategy_variant="equal")
        try:
            weights = adapter(simulator.state)

            self.assertEqual(set(weights.keys()), set(KNOWN_MARKET_IDS))
            self.assertLessEqual(sum(weights.values()), BIPS_DENOMINATOR)
            self.assertTrue(all(isinstance(weight, int) and weight >= 0 for weight in weights.values()))
        finally:
            adapter.close()

    def test_external_baseline_policy_builder_includes_all_report_variants(self) -> None:
        policies = build_external_baseline_policies()
        try:
            self.assertEqual(
                tuple(policies.keys()),
                (
                    "ts_static_equal",
                    "ts_static_tvl",
                    "ts_rule_apy",
                    "ts_rule_apy_tvl",
                ),
            )
        finally:
            for policy in policies.values():
                close = getattr(policy, "close", None)
                if close is not None:
                    close()

    def test_ts_rule_adapter_returns_valid_policy_weights(self) -> None:
        simulator = self._build_short_simulator_factory()()
        simulator.reset(initial_total_assets="1000")
        adapter = TsRulePolicyAdapter(strategy_variant="apyTvl")
        try:
            weights = adapter(simulator.state)

            self.assertEqual(set(weights.keys()), set(KNOWN_MARKET_IDS))
            self.assertLessEqual(sum(weights.values()), BIPS_DENOMINATOR)
            self.assertTrue(all(isinstance(weight, int) and weight >= 0 for weight in weights.values()))
        finally:
            adapter.close()

    def test_compare_policies_runs_with_python_and_ts_policies(self) -> None:
        results = compare_policies(
            self._build_short_simulator_factory(),
            {
                "equal_weight": build_baseline_policies()["equal_weight"],
                "ts_static_equal": TsStaticPolicyAdapter(strategy_variant="equal"),
                "ts_static_tvl": TsStaticPolicyAdapter(strategy_variant="tvlWeighted"),
                "ts_rule_apy": TsRulePolicyAdapter(strategy_variant="apyChasing"),
                "ts_rule_apy_tvl": TsRulePolicyAdapter(strategy_variant="apyTvl"),
            },
            initial_total_assets="1000",
        )

        self.assertEqual(
            set(results.keys()),
            {
                "equal_weight",
                "ts_static_equal",
                "ts_static_tvl",
                "ts_rule_apy",
                "ts_rule_apy_tvl",
            },
        )
        for name, artifact in results.items():
            self.assertEqual(artifact.metrics["policy_name"], name)
            self.assertGreaterEqual(artifact.metrics["num_steps"], 1)
            self.assertIn("final_total_assets", artifact.metrics)


if __name__ == "__main__":
    unittest.main()
