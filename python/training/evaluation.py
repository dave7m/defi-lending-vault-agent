from __future__ import annotations

"""Evaluate TD3-BC and baseline policies on a held-out simulator test window."""

import argparse
import logging
import os
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from .backtest import (
    build_test_window_simulator,
    compare_policies,
    describe_market_dataset,
    write_evaluation_summary,
    write_evaluation_summary_csv,
    write_policy_trajectory_csvs,
    write_trajectory_csv,
)
from .external_policies import build_external_baseline_policies
from .policies import TD3BCPolicyAdapter, build_baseline_policies, load_td3bc_policy
from .policy_runtime import normalize_market_id
from .types import DEFAULT_INITIAL_TOTAL_ASSETS, KNOWN_MARKET_IDS, RewardConfig

LOGGER = logging.getLogger(__name__)

DEFAULT_REPORT_BASELINE_POLICY_NAMES = ("no_op", "equal_weight")


def _resolve_trajectory_output_dir(trajectory_output_path: str | Path) -> Path:
    path = Path(trajectory_output_path)
    if path.suffix.lower() == ".csv":
        return path.parent
    return path


def build_evaluation_policies(
    *,
    checkpoint_path: str | Path,
    initial_total_assets: str = DEFAULT_INITIAL_TOTAL_ASSETS,
    include_ts_external_policies: bool = True,
):
    LOGGER.info("Loading RL checkpoint from %s", checkpoint_path)
    rl_policy = load_td3bc_policy(checkpoint_path)
    if rl_policy.initial_total_assets != str(initial_total_assets):
        raise ValueError(
            "TD3-BC checkpoint initial_total_assets does not match evaluation initial_total_assets. "
            f"Checkpoint has {rl_policy.initial_total_assets!r}, expected {initial_total_assets!r}. "
            "Regenerate transitions and retrain the checkpoint with the current raw-unit pipeline."
        )
    python_baselines = build_baseline_policies()
    policies = {
        "td3_bc": rl_policy,
        **{
            policy_name: python_baselines[policy_name]
            for policy_name in DEFAULT_REPORT_BASELINE_POLICY_NAMES
        },
    }
    LOGGER.info("Loaded Python policies: %s", ", ".join(policies.keys()))
    if include_ts_external_policies:
        LOGGER.info("Including TS external baseline policies")
        external_policies = build_external_baseline_policies()
        _validate_market_order_compatibility(
            rl_policy=rl_policy,
            external_policies=external_policies,
        )
        policies = {**policies, **external_policies}
        LOGGER.info("Loaded TS policies: %s", ", ".join(external_policies.keys()))
    else:
        LOGGER.info("TS external baseline policies disabled")
    LOGGER.info("Final evaluation policy set: %s", ", ".join(policies.keys()))
    return policies


def _validate_market_order_compatibility(
    *,
    rl_policy: TD3BCPolicyAdapter,
    external_policies: dict[str, object],
) -> None:
    expected_market_ids = [normalize_market_id(market_id) for market_id in KNOWN_MARKET_IDS]
    rl_market_ids = [normalize_market_id(market_id) for market_id in rl_policy.market_ids]
    LOGGER.info("Validating market order compatibility against %s", expected_market_ids)
    if rl_market_ids != expected_market_ids:
        raise ValueError(
            "RL checkpoint market_ids do not match evaluation market order. "
            f"Expected {expected_market_ids}, got {rl_market_ids}."
        )

    for policy_name, policy in external_policies.items():
        raw_market_ids = getattr(policy, "market_ids", None)
        if raw_market_ids is None:
            raise ValueError(f"External policy {policy_name} is missing market_ids metadata")
        external_market_ids = [normalize_market_id(market_id) for market_id in raw_market_ids]
        if external_market_ids != expected_market_ids:
            raise ValueError(
                f"External policy {policy_name} market_ids do not match evaluation market order. "
                f"Expected {expected_market_ids}, got {external_market_ids}."
            )
    LOGGER.info("Market order compatibility check passed")


def evaluate_policies(
    *,
    dataset_path: str | Path,
    transitions_path: str | Path,
    checkpoint_path: str | Path,
    summary_output_path: str | Path,
    summary_csv_output_path: str | Path = "python/data/processed/evaluation_summary.csv",
    trajectory_output_path: str | Path | None = None,
    initial_total_assets: str = DEFAULT_INITIAL_TOTAL_ASSETS,
    volatility_penalty_rate: str = "0",
    volatility_window_steps: int = 24,
    rebalance_materiality_bips: int = 10,
    include_ts_external_policies: bool = True,
) -> dict[str, Any]:
    LOGGER.info(
        "Starting evaluation with dataset=%s transitions=%s checkpoint=%s",
        dataset_path,
        transitions_path,
        checkpoint_path,
    )
    policies = build_evaluation_policies(
        checkpoint_path=checkpoint_path,
        initial_total_assets=initial_total_assets,
        include_ts_external_policies=include_ts_external_policies,
    )
    reward_config = RewardConfig(
        volatility_penalty_rate=Decimal(volatility_penalty_rate),
        volatility_window_steps=volatility_window_steps,
        rebalance_materiality_bips=rebalance_materiality_bips,
    )

    def simulator_factory():
        simulator, _ = build_test_window_simulator(
            dataset_path,
            transitions_path,
            initial_total_assets=initial_total_assets,
            reward_config=reward_config,
        )
        return simulator

    LOGGER.info("Running backtests for %d policies", len(policies))
    results = compare_policies(
        simulator_factory,
        policies,
        initial_total_assets=initial_total_assets,
    )
    trajectory_paths: dict[str, str] = {}
    if trajectory_output_path is not None:
        trajectory_output_dir = _resolve_trajectory_output_dir(trajectory_output_path)
        trajectory_paths = write_policy_trajectory_csvs(
            trajectory_output_dir,
            results=results,
        )
        legacy_trajectory_path = Path(trajectory_output_path)
        if legacy_trajectory_path.suffix.lower() == ".csv":
            write_trajectory_csv(legacy_trajectory_path, results["td3_bc"])
        LOGGER.info("Wrote per-policy trajectory CSVs to %s", trajectory_output_dir)
    _, window_metadata = build_test_window_simulator(
        dataset_path,
        transitions_path,
        initial_total_assets=initial_total_assets,
        reward_config=reward_config,
    )
    metadata = {
        **describe_market_dataset(dataset_path),
        **window_metadata,
        "checkpoint_path": str(Path(checkpoint_path)),
        "reward_config": {
            "volatility_penalty_rate": volatility_penalty_rate,
            "volatility_window_steps": volatility_window_steps,
            "rebalance_materiality_bips": rebalance_materiality_bips,
        },
        "external_policy_mode": "enabled" if include_ts_external_policies else "disabled",
        "trajectory_paths": trajectory_paths,
    }
    LOGGER.info("Evaluation window metadata: %s", window_metadata["window"])
    write_evaluation_summary(summary_output_path, metadata=metadata, results=results)
    LOGGER.info("Wrote JSON summary to %s", summary_output_path)
    write_evaluation_summary_csv(summary_csv_output_path, results=results)
    LOGGER.info("Wrote CSV summary to %s", summary_csv_output_path)
    LOGGER.info("Evaluation completed")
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
        "--summary-csv-output",
        default="python/data/processed/evaluation_summary.csv",
        help="Where to write the evaluation summary CSV.",
    )
    parser.add_argument(
        "--trajectory-output",
        default="python/data/processed/trajectories",
        help=(
            "Directory for per-policy trajectory CSVs. If a .csv path is provided, "
            "per-policy files are written to its parent and the TD3-BC legacy CSV is also written there."
        ),
    )
    parser.add_argument(
        "--initial-total-assets",
        default=DEFAULT_INITIAL_TOTAL_ASSETS,
        help="Initial simulated vault asset balance in raw asset base units.",
    )
    parser.add_argument(
        "--volatility-penalty-rate",
        default="0",
        help="Decimal coefficient for simulator volatility penalty: lambda_vol * sigma_t.",
    )
    parser.add_argument(
        "--volatility-window-steps",
        type=int,
        default=24,
        help="Episode-local rolling window length used to compute volatility sigma_t.",
    )
    parser.add_argument(
        "--rebalance-materiality-bips",
        type=int,
        default=10,
        help=(
            "Minimum candidate turnover in bips required to execute a rebalance, "
            "charge gas, and count a material reallocation."
        ),
    )
    parser.add_argument(
        "--include-ts-external-policies",
        action="store_true",
        help="Include TS static and rule-based policies via the canonical runner adapter.",
    )
    parser.add_argument(
        "--exclude-ts-external-policies",
        action="store_false",
        dest="include_ts_external_policies",
        help="Disable TS static and rule-based policies for debugging.",
    )
    parser.set_defaults(include_ts_external_policies=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    results = evaluate_policies(
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path,
        checkpoint_path=args.checkpoint_path,
        summary_output_path=args.summary_output,
        summary_csv_output_path=args.summary_csv_output,
        trajectory_output_path=args.trajectory_output,
        initial_total_assets=args.initial_total_assets,
        volatility_penalty_rate=args.volatility_penalty_rate,
        volatility_window_steps=args.volatility_window_steps,
        rebalance_materiality_bips=args.rebalance_materiality_bips,
        include_ts_external_policies=args.include_ts_external_policies,
    )
    for name, artifact in results.items():
        metrics = artifact.metrics
        print(
            f"{name:12s} | final_assets={metrics['final_total_assets']:.4f} | "
            f"return={metrics['cumulative_return']:.6f} | "
            f"annualized_return={metrics['annualized_return']:.6f} | "
            f"mean_reward={metrics['mean_hourly_reward']:.6f} | "
            f"reallocations={metrics['number_of_reallocations']}"
        )


if __name__ == "__main__":
    main()
