from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    from training.backtest import (
        build_test_window_simulator,
        compare_policies,
        run_backtest,
        write_evaluation_summary_csv,
    )
    from training.evaluation import (
        _validate_market_order_compatibility,
        build_evaluation_policies,
        evaluate_policies,
    )
    from training.external_policies import build_external_baseline_policies
    from training.ml_dataset import build_transition_dataset_splits
    from training.train_td3bc_multi_seed import (
        build_aggregate_statistics,
        parse_seed_list,
        run_td3bc_multi_seed,
    )
    from training.policies import build_baseline_policies, load_td3bc_policy
    from training.td3bc import TD3BCAgent
    from training.train_td3bc_from_market_data import load_or_generate_transition_payload
    from training.transitions import (
        STATE_SCHEMA_VERSION,
        get_action_feature_names,
        get_state_feature_names,
    )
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

    def _checkpoint_metadata(self, splits, market_ids=None) -> dict[str, object]:
        resolved_market_ids = list(market_ids or KNOWN_MARKET_IDS)
        return {
            "state_dim": len(splits.train.states[0]),
            "action_dim": len(splits.train.actions[0]),
            "market_ids": resolved_market_ids,
            "state_schema_version": STATE_SCHEMA_VERSION,
            "state_feature_names": get_state_feature_names(resolved_market_ids),
            "action_feature_names": get_action_feature_names(resolved_market_ids),
            "initial_total_assets": "1000",
            "train_state_stats": {
                "mean": splits.train.state_stats.mean,
                "std": splits.train.state_stats.std,
            },
        }

    def test_backtest_runs_end_to_end_and_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            transitions_path = tmpdir_path / "transitions.json"
            checkpoint_path = tmpdir_path / "td3bc_policy.pt"
            summary_path = tmpdir_path / "evaluation_summary.json"
            summary_csv_path = tmpdir_path / "evaluation_summary.csv"
            trajectory_path = tmpdir_path / "trajectories"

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
                metadata=self._checkpoint_metadata(splits),
            )

            results = evaluate_policies(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                checkpoint_path=checkpoint_path,
                summary_output_path=summary_path,
                summary_csv_output_path=summary_csv_path,
                trajectory_output_path=trajectory_path,
                initial_total_assets="1000",
                include_ts_external_policies=False,
            )

            self.assertTrue(summary_path.exists())
            self.assertTrue(summary_csv_path.exists())
            self.assertTrue(trajectory_path.exists())
            expected_trajectory_names = {
                "trajectory_td3_bc.csv",
                "trajectory_no_op.csv",
            }
            self.assertEqual(
                {path.name for path in trajectory_path.glob("trajectory_*.csv")},
                expected_trajectory_names,
            )
            with summary_path.open("r", encoding="utf-8") as handle:
                summary_payload = json.load(handle)
            self.assertEqual(
                set(summary_payload["metadata"]["trajectory_paths"].keys()),
                {"td3_bc", "no_op"},
            )
            with (trajectory_path / "trajectory_no_op.csv").open(
                "r", encoding="utf-8", newline=""
            ) as handle:
                trajectory_rows = list(csv.DictReader(handle))
            self.assertGreater(len(trajectory_rows), 1)
            self.assertIn("step_index", trajectory_rows[0])
            self.assertIn("cumulative_reward", trajectory_rows[0])
            self.assertIn("drawdown", trajectory_rows[0])
            self.assertIn(f"{KNOWN_MARKET_IDS[0]}_weight_bips", trajectory_rows[0])
            self.assertIn("td3_bc", results)
            self.assertIn("no_op", results)
            self.assertNotIn("equal_weight", results)
            self.assertNotIn("ts_static_equal", results)
            self.assertNotIn("ts_static_tvl", results)
            self.assertNotIn("ts_rule_apy", results)
            self.assertNotIn("ts_rule_apy_tvl", results)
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
                metadata=self._checkpoint_metadata(splits),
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
                    "annualized_return",
                    "total_turnover_assets",
                    "number_of_reallocations",
                    "material_reallocation_steps",
                    "target_change_steps",
                    "zero_turnover_rebalance_steps",
                    "total_gas_cost",
                    "max_drawdown",
                    "sharpe_like_ratio",
                ):
                    self.assertIn(key, metrics)

    def test_evaluation_policy_set_includes_ts_external_policies_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            checkpoint_path = tmpdir_path / "td3bc_policy.pt"

            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=tmpdir_path / "transitions.json",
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
                metadata=self._checkpoint_metadata(splits),
            )

            policies = build_evaluation_policies(
                checkpoint_path=checkpoint_path,
                initial_total_assets="1000",
            )

            self.assertEqual(
                tuple(policies.keys()),
                (
                    "td3_bc",
                    "no_op",
                    "ts_static_equal",
                    "ts_static_tvl",
                    "ts_rule_apy",
                    "ts_rule_apy_tvl",
                ),
            )
            self.assertNotIn("rule_based", policies)

    def test_evaluation_policy_set_can_disable_ts_external_policies(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            checkpoint_path = tmpdir_path / "td3bc_policy.pt"

            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=tmpdir_path / "transitions.json",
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
                metadata=self._checkpoint_metadata(splits),
            )

            policies = build_evaluation_policies(
                checkpoint_path=checkpoint_path,
                initial_total_assets="1000",
                include_ts_external_policies=False,
            )

            self.assertNotIn("ts_static_equal", policies)
            self.assertNotIn("ts_static_tvl", policies)
            self.assertNotIn("ts_rule_apy", policies)
            self.assertNotIn("ts_rule_apy_tvl", policies)
            self.assertNotIn("equal_weight", policies)
            self.assertEqual(tuple(policies.keys()), ("td3_bc", "no_op"))

    def test_market_order_compatibility_check_fails_fast(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            checkpoint_path = tmpdir_path / "td3bc_policy.pt"

            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=tmpdir_path / "transitions.json",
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
            reversed_market_ids = list(reversed(KNOWN_MARKET_IDS))
            agent.save(
                str(checkpoint_path),
                metadata=self._checkpoint_metadata(splits, market_ids=reversed_market_ids),
            )

            rl_policy = load_td3bc_policy(checkpoint_path)
            external_policies = build_external_baseline_policies()

            with self.assertRaisesRegex(ValueError, "RL checkpoint market_ids do not match evaluation market order"):
                _validate_market_order_compatibility(
                    rl_policy=rl_policy,
                    external_policies=external_policies,
                )

    def test_summary_csv_writer_outputs_one_row_per_strategy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            csv_path = tmpdir_path / "summary.csv"
            results = {
                "equal_weight": type("Artifact", (), {"metrics": {
                    "policy_name": "equal_weight",
                    "num_steps": 3,
                    "initial_total_assets": 1000.0,
                    "final_total_assets": 1010.0,
                    "cumulative_return": 0.01,
                    "annualized_return": 0.12,
                    "mean_hourly_reward": 0.2,
                    "total_turnover_assets": 50.0,
                    "total_turnover_bips": 500,
                    "number_of_reallocations": 1,
                    "material_reallocation_steps": 1,
                    "target_change_steps": 3,
                    "zero_turnover_rebalance_steps": 2,
                    "number_of_liquidity_constrained_steps": 0,
                    "total_constrained_deallocation_assets": 0.0,
                    "total_gas_cost": 0.5,
                    "max_drawdown": 0.0,
                    "sharpe_like_ratio": 1.2,
                }})(),
                "ts_static_equal": type("Artifact", (), {"metrics": {
                    "policy_name": "ts_static_equal",
                    "num_steps": 3,
                    "initial_total_assets": 1000.0,
                    "final_total_assets": 1008.0,
                    "cumulative_return": 0.008,
                    "annualized_return": 0.1,
                    "mean_hourly_reward": 0.18,
                    "total_turnover_assets": 40.0,
                    "total_turnover_bips": 400,
                    "number_of_reallocations": 1,
                    "material_reallocation_steps": 1,
                    "target_change_steps": 2,
                    "zero_turnover_rebalance_steps": 1,
                    "number_of_liquidity_constrained_steps": 0,
                    "total_constrained_deallocation_assets": 0.0,
                    "total_gas_cost": 0.4,
                    "max_drawdown": 0.0,
                    "sharpe_like_ratio": 1.1,
                }})(),
            }

            write_evaluation_summary_csv(csv_path, results=results)

            self.assertTrue(csv_path.exists())
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                rows = list(reader)

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["policy_name"], "equal_weight")
            self.assertEqual(rows[1]["policy_name"], "ts_static_equal")
            self.assertIn("final_total_assets", reader.fieldnames)
            self.assertIn("annualized_return", reader.fieldnames)
            self.assertIn("sharpe_like_ratio", reader.fieldnames)
            self.assertIn("material_reallocation_steps", reader.fieldnames)
            self.assertIn("target_change_steps", reader.fieldnames)
            self.assertIn("zero_turnover_rebalance_steps", reader.fieldnames)
            self.assertIn("number_of_liquidity_constrained_steps", reader.fieldnames)
            self.assertIn("total_constrained_deallocation_assets", reader.fieldnames)

    def test_equal_weight_reallocation_count_uses_material_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "transitions.json"
            load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
            )
            simulator, _ = build_test_window_simulator(
                self.dataset_path,
                transitions_path,
                initial_total_assets="1000",
            )
            artifact = run_backtest(
                simulator,
                build_baseline_policies()["equal_weight"],
                policy_name="equal_weight",
                initial_total_assets="1000",
            )

        metrics = artifact.metrics
        self.assertEqual(metrics["num_steps"], 400)
        self.assertEqual(metrics["number_of_reallocations"], 1)
        self.assertEqual(metrics["material_reallocation_steps"], 1)
        self.assertGreater(metrics["target_change_steps"], metrics["material_reallocation_steps"])
        self.assertGreater(metrics["zero_turnover_rebalance_steps"], 0)

    def test_multi_seed_helpers_parse_seeds_and_compute_aggregate_statistics(self) -> None:
        self.assertEqual(parse_seed_list("1, 2,3"), [1, 2, 3])

        stats = build_aggregate_statistics(
            [
                {
                    "final_total_assets": 100.0,
                    "cumulative_return": 0.01,
                    "annualized_return": 0.10,
                    "total_gas_cost": 1.0,
                    "total_turnover_assets": 10.0,
                    "total_turnover_bips": 100,
                    "number_of_reallocations": 2,
                    "material_reallocation_steps": 2,
                    "target_change_steps": 5,
                    "zero_turnover_rebalance_steps": 3,
                    "number_of_liquidity_constrained_steps": 1,
                    "total_constrained_deallocation_assets": 12.0,
                    "max_drawdown": 0.0,
                    "sharpe_like_ratio": 1.0,
                    "best_validation_policy_loss": 0.2,
                    "final_validation_policy_loss": 0.3,
                },
                {
                    "final_total_assets": 104.0,
                    "cumulative_return": 0.02,
                    "annualized_return": 0.20,
                    "total_gas_cost": 3.0,
                    "total_turnover_assets": 14.0,
                    "total_turnover_bips": 140,
                    "number_of_reallocations": 4,
                    "material_reallocation_steps": 4,
                    "target_change_steps": 6,
                    "zero_turnover_rebalance_steps": 2,
                    "number_of_liquidity_constrained_steps": 3,
                    "total_constrained_deallocation_assets": 18.0,
                    "max_drawdown": 0.01,
                    "sharpe_like_ratio": 2.0,
                    "best_validation_policy_loss": 0.1,
                    "final_validation_policy_loss": 0.4,
                },
            ]
        )

        self.assertEqual(stats["final_total_assets"]["mean"], 102.0)
        self.assertEqual(stats["final_total_assets"]["min"], 100.0)
        self.assertEqual(stats["final_total_assets"]["max"], 104.0)
        self.assertEqual(stats["number_of_reallocations"]["mean"], 3.0)
        self.assertEqual(stats["material_reallocation_steps"]["mean"], 3.0)
        self.assertEqual(stats["target_change_steps"]["mean"], 5.5)
        self.assertEqual(stats["number_of_liquidity_constrained_steps"]["mean"], 2.0)
        self.assertEqual(stats["total_constrained_deallocation_assets"]["mean"], 15.0)

    def test_multi_seed_runner_writes_aggregate_artifacts_with_stable_layout(self) -> None:
        class FakeArtifact:
            def __init__(self, seed: int) -> None:
                self.metrics = {
                    "policy_name": "td3_bc",
                    "num_steps": 2,
                    "initial_total_assets": 1000.0,
                    "final_total_assets": 1000.0 + seed,
                    "cumulative_return": seed / 1000.0,
                    "annualized_return": seed / 100.0,
                    "mean_hourly_reward": 1.0,
                    "total_turnover_assets": float(seed * 10),
                    "total_turnover_bips": seed * 100,
                    "number_of_reallocations": seed,
                    "material_reallocation_steps": seed,
                    "target_change_steps": seed + 1,
                    "zero_turnover_rebalance_steps": 1,
                    "number_of_liquidity_constrained_steps": seed + 2,
                    "total_constrained_deallocation_assets": float(seed * 3),
                    "total_gas_cost": seed / 10.0,
                    "max_drawdown": seed / 10000.0,
                    "sharpe_like_ratio": float(seed),
                }

        def fake_train(**kwargs):
            seed = int(kwargs["seed"])
            return {
                "training": {
                    "best_validation_policy_loss": seed / 100.0,
                    "final_validation_policy_loss": seed / 50.0,
                    "final_training_metrics": {"actor_loss": 1.0},
                    "save_best_only": False,
                },
                "evaluation_results": {"td3_bc": FakeArtifact(seed)},
            }

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("training.train_td3bc_multi_seed.train_td3bc_from_market_data", fake_train):
                result = run_td3bc_multi_seed(
                    seeds=[1, 2],
                    output_dir=tmpdir,
                    dataset_path=self.dataset_path,
                    epochs=1,
                    include_ts_external_policies=False,
                )

            aggregate_json_path = Path(result["aggregate_json_path"])
            aggregate_csv_path = Path(result["aggregate_csv_path"])

            self.assertTrue(aggregate_json_path.exists())
            self.assertTrue(aggregate_csv_path.exists())
            self.assertEqual(
                aggregate_json_path,
                Path(tmpdir) / "aggregate" / "multi_seed_summary.json",
            )

            payload = result["payload"]
            self.assertEqual(payload["metadata"]["seeds"], [1, 2])
            self.assertIn("1", payload["per_seed"])
            self.assertEqual(
                payload["td3_bc_aggregate_statistics"]["final_total_assets"]["mean"],
                1001.5,
            )

            with aggregate_csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual([row["row_type"] for row in rows], ["seed", "seed", "mean", "std", "min", "max"])


if __name__ == "__main__":
    unittest.main()
