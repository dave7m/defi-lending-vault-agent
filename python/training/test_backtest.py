from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from training.backtest import build_test_window_simulator, compare_policies
    from training.evaluation import evaluate_policies
    from training.ml_dataset import build_transition_dataset_splits
    from training.policies import build_baseline_policies, load_td3bc_policy
    from training.td3bc import TD3BCAgent
    from training.train_td3bc_from_market_data import load_or_generate_transition_payload
    from training.types import KNOWN_MARKET_IDS

    HAS_TORCH = True
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is required for TD3-BC backtest tests")
class BacktestEvaluationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_path = (
            Path(__file__).resolve().parents[1] / "data" / "raw" / "morpho_market_dataset.json"
        )

    def test_training_and_evaluation_share_market_driven_simulator(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "transitions.json"
            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
            )

            simulator, metadata = build_test_window_simulator(
                self.dataset_path,
                transitions_path,
                initial_total_assets="1000",
            )

        self.assertEqual(metadata["simulator_core"], "MarketDrivenVaultSimulator")
        self.assertEqual(payload["simulator_core"], "MarketDrivenVaultSimulator")
        self.assertEqual(simulator.__class__.__name__, "MarketDrivenVaultSimulator")

    def test_backtest_runs_end_to_end_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            transitions_path = tmpdir_path / "transitions.json"
            checkpoint_path = tmpdir_path / "td3bc_policy.pt"
            summary_path = tmpdir_path / "evaluation_summary.json"
            trajectory_path = tmpdir_path / "trajectory.csv"

            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
            )
            splits = build_transition_dataset_splits(payload)

            agent = TD3BCAgent(
                state_dim=len(splits.train.states[0]),
                action_dim=len(splits.train.actions[0]),
                device="cpu",
            )
            agent.save(
                str(checkpoint_path),
                metadata={
                    "state_dim": len(splits.train.states[0]),
                    "action_dim": len(splits.train.actions[0]),
                    "train_state_stats": {
                        "mean": splits.train.state_stats.mean,
                        "std": splits.train.state_stats.std,
                    },
                    "market_ids": list(KNOWN_MARKET_IDS),
                },
            )

            results = evaluate_policies(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                checkpoint_path=checkpoint_path,
                summary_output_path=summary_path,
                trajectory_output_path=trajectory_path,
                initial_total_assets="1000",
            )

            self.assertTrue(summary_path.exists())
            self.assertTrue(trajectory_path.exists())
            self.assertIn("td3_bc", results)
            self.assertGreater(results["td3_bc"].metrics["num_steps"], 0)

    def test_metrics_exist_for_rl_and_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            transitions_path = tmpdir_path / "transitions.json"
            checkpoint_path = tmpdir_path / "td3bc_policy.pt"

            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
            )
            splits = build_transition_dataset_splits(payload)
            agent = TD3BCAgent(
                state_dim=len(splits.train.states[0]),
                action_dim=len(splits.train.actions[0]),
                device="cpu",
            )
            agent.save(
                str(checkpoint_path),
                metadata={
                    "state_dim": len(splits.train.states[0]),
                    "action_dim": len(splits.train.actions[0]),
                    "train_state_stats": {
                        "mean": splits.train.state_stats.mean,
                        "std": splits.train.state_stats.std,
                    },
                    "market_ids": list(KNOWN_MARKET_IDS),
                },
            )

            rl_policy = load_td3bc_policy(checkpoint_path)
            baselines = build_baseline_policies()

            def simulator_factory():
                simulator, _ = build_test_window_simulator(
                    self.dataset_path,
                    transitions_path,
                    initial_total_assets="1000",
                )
                return simulator

            results = compare_policies(
                simulator_factory,
                {"td3_bc": rl_policy, **baselines},
                initial_total_assets="1000",
            )

            for name in ("td3_bc", "rule_based", "equal_weight", "no_op"):
                self.assertIn(name, results)
                metrics = results[name].metrics
                for key in (
                    "cumulative_return",
                    "final_total_assets",
                    "mean_hourly_reward",
                    "total_turnover_assets",
                    "number_of_reallocations",
                    "total_gas_cost",
                    "max_drawdown",
                    "sharpe_like_ratio",
                ):
                    self.assertIn(key, metrics)


if __name__ == "__main__":
    unittest.main()
