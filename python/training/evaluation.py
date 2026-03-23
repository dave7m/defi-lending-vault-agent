from __future__ import annotations

"""Evaluate TD3-BC and baseline policies on a held-out simulator test window."""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

try:
    from .backtest import (
        build_test_window_simulator,
        compare_policies,
        describe_market_dataset,
        write_evaluation_summary,
        write_trajectory_csv,
    )
    from .policies import build_baseline_policies, load_td3bc_policy
except ImportError:
    from training.backtest import (
        build_test_window_simulator,
        compare_policies,
        describe_market_dataset,
        write_evaluation_summary,
        write_trajectory_csv,
    )
    from training.policies import build_baseline_policies, load_td3bc_policy


def evaluate_policies(
    *,
    dataset_path: str | Path,
    transitions_path: str | Path,
    checkpoint_path: str | Path,
    summary_output_path: str | Path,
    trajectory_output_path: str | Path | None = None,
    initial_total_assets: str = "1000000",
) -> dict[str, Any]:
    rl_policy = load_td3bc_policy(checkpoint_path)
    policies = {"td3_bc": rl_policy, **build_baseline_policies()}

    def simulator_factory():
        simulator, _ = build_test_window_simulator(
            dataset_path,
            transitions_path,
            initial_total_assets=initial_total_assets,
        )
        return simulator

    results = compare_policies(
        simulator_factory,
        policies,
        initial_total_assets=initial_total_assets,
    )
    _, window_metadata = build_test_window_simulator(
        dataset_path,
        transitions_path,
        initial_total_assets=initial_total_assets,
    )
    metadata = {
        **describe_market_dataset(dataset_path),
        **window_metadata,
        "checkpoint_path": str(Path(checkpoint_path)),
    }
    write_evaluation_summary(summary_output_path, metadata=metadata, results=results)
    if trajectory_output_path is not None:
        write_trajectory_csv(trajectory_output_path, results["td3_bc"])
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        default="python/data/raw/morpho_market_dataset.json",
        help="Path to the historical Morpho market dataset JSON.",
    )
    parser.add_argument(
        "--transitions-path",
        default="python/data/processed/morpho_market_transitions.json",
        help="Path to the simulator-generated transition dataset JSON.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="python/data/processed/td3bc_policy.pt",
        help="Path to the trained TD3-BC checkpoint.",
    )
    parser.add_argument(
        "--summary-output",
        default="python/data/processed/evaluation_summary.json",
        help="Where to write the evaluation summary JSON.",
    )
    parser.add_argument(
        "--trajectory-output",
        default="python/data/processed/test_trajectory.csv",
        help="Where to write the TD3-BC test trajectory CSV.",
    )
    parser.add_argument(
        "--initial-total-assets",
        default="1000000",
        help="Initial simulated vault asset balance for held-out evaluation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results = evaluate_policies(
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path,
        checkpoint_path=args.checkpoint_path,
        summary_output_path=args.summary_output,
        trajectory_output_path=args.trajectory_output,
        initial_total_assets=args.initial_total_assets,
    )
    for name, artifact in results.items():
        metrics = artifact.metrics
        print(
            f"{name:12s} | final_assets={metrics['final_total_assets']:.4f} | "
            f"return={metrics['cumulative_return']:.6f} | "
            f"mean_reward={metrics['mean_hourly_reward']:.6f} | "
            f"reallocations={metrics['number_of_reallocations']}"
        )


if __name__ == "__main__":
    main()
