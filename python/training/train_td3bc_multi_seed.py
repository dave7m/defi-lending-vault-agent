from __future__ import annotations

"""Run TD3-BC training/evaluation across multiple seeds and aggregate report metrics."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from .train_td3bc_from_market_data import train_td3bc_from_market_data
from .types import DEFAULT_INITIAL_TOTAL_ASSETS

DEFAULT_SEEDS = (1, 2, 3, 4, 5)
DEFAULT_OUTPUT_DIR = "python/data/processed/td3bc_multi_seed"
AGGREGATE_METRIC_NAMES = (
    "final_total_assets",
    "cumulative_return",
    "annualized_return",
    "total_gas_cost",
    "total_turnover_assets",
    "total_turnover_bips",
    "number_of_reallocations",
    "material_reallocation_steps",
    "target_change_steps",
    "zero_turnover_rebalance_steps",
    "number_of_liquidity_constrained_steps",
    "total_constrained_deallocation_assets",
    "max_drawdown",
    "sharpe_like_ratio",
    "best_validation_policy_loss",
    "final_validation_policy_loss",
)


def parse_seed_list(raw: str) -> list[int]:
    seeds: list[int] = []
    for chunk in raw.split(","):
        value = chunk.strip()
        if not value:
            continue
        seed = int(value)
        if seed < 0:
            raise ValueError("seeds must be non-negative integers")
        seeds.append(seed)
    if not seeds:
        raise ValueError("at least one seed is required")
    return seeds


def format_seed_dir(seed: int) -> str:
    return f"seed_{seed:04d}"


def finite_number(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric):
        return None
    return numeric


def summarize_metric(values: Iterable[Any]) -> dict[str, float | None]:
    numeric_values = [value for value in (finite_number(v) for v in values) if value is not None]
    if not numeric_values:
        return {"mean": None, "std": None, "min": None, "max": None}
    return {
        "mean": mean(numeric_values),
        "std": pstdev(numeric_values) if len(numeric_values) > 1 else 0.0,
        "min": min(numeric_values),
        "max": max(numeric_values),
    }


def make_json_safe(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_json_safe(item) for item in value]
    return value


def build_aggregate_statistics(per_seed_rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, float | None]]:
    return {
        metric_name: summarize_metric(row.get(metric_name) for row in per_seed_rows)
        for metric_name in AGGREGATE_METRIC_NAMES
    }


def write_json(path: str | Path, payload: Any) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    with resolved.open("w", encoding="utf-8") as handle:
        json.dump(make_json_safe(payload), handle, indent=2, allow_nan=False)
        handle.write("\n")


def write_aggregate_csv(
    path: str | Path,
    *,
    per_seed_rows: Sequence[dict[str, Any]],
    aggregate_statistics: dict[str, dict[str, float | None]],
) -> None:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "row_type",
        "seed",
        "checkpoint_path",
        "summary_output_path",
        "summary_csv_output_path",
        "trajectory_output_path",
        *AGGREGATE_METRIC_NAMES,
    ]
    with resolved.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_seed_rows:
            writer.writerow({"row_type": "seed", **row})
        for statistic_name in ("mean", "std", "min", "max"):
            writer.writerow(
                {
                    "row_type": statistic_name,
                    "seed": "",
                    **{
                        metric_name: aggregate_statistics[metric_name][statistic_name]
                        for metric_name in AGGREGATE_METRIC_NAMES
                    },
                }
            )


def run_td3bc_multi_seed(
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    dataset_path: str | Path = "python/data/raw/morpho_market_dataset.json",
    transitions_path: str | Path | None = None,
    policy_name: str = "yield_chasing",
    initial_setup: str = "equal_weight",
    custom_initial_weights_json: str = "",
    initial_total_assets: str = DEFAULT_INITIAL_TOTAL_ASSETS,
    epochs: int = 100,
    volatility_penalty_rate: str = "0",
    volatility_window_steps: int = 24,
    rebalance_materiality_bips: int = 10,
    batch_size: int = 64,
    eval_every: int = 1,
    save_best_only: bool = False,
    include_ts_external_policies: bool = True,
) -> dict[str, Any]:
    output_root = Path(output_dir)
    seeds_root = output_root / "seeds"
    aggregate_dir = output_root / "aggregate"
    shared_transitions_path = (
        Path(transitions_path)
        if transitions_path is not None
        else output_root / "shared" / "morpho_market_transitions.json"
    )

    per_seed_rows: list[dict[str, Any]] = []
    per_seed_policies: dict[str, dict[str, Any]] = {}

    for seed in seeds:
        seed_dir = seeds_root / format_seed_dir(seed)
        checkpoint_path = seed_dir / "checkpoints" / "td3bc_policy.pt"
        summary_output_path = seed_dir / "evaluation" / "evaluation_summary.json"
        summary_csv_output_path = seed_dir / "evaluation" / "evaluation_summary.csv"
        trajectory_output_path = seed_dir / "evaluation" / "trajectories"

        print(f"\n=== TD3-BC seed {seed} ===")
        result = train_td3bc_from_market_data(
            dataset_path=dataset_path,
            transitions_path=shared_transitions_path,
            policy_name=policy_name,
            initial_setup=initial_setup,
            custom_initial_weights_json=custom_initial_weights_json,
            initial_total_assets=initial_total_assets,
            epochs=epochs,
            volatility_penalty_rate=volatility_penalty_rate,
            volatility_window_steps=volatility_window_steps,
            rebalance_materiality_bips=rebalance_materiality_bips,
            batch_size=batch_size,
            eval_every=eval_every,
            save_best_only=save_best_only,
            seed=seed,
            checkpoint_path=checkpoint_path,
            summary_output_path=summary_output_path,
            summary_csv_output_path=summary_csv_output_path,
            trajectory_output_path=trajectory_output_path,
            include_ts_external_policies=include_ts_external_policies,
            regenerate_incompatible_transitions=transitions_path is None,
        )
        td3_metrics = result["evaluation_results"]["td3_bc"].metrics
        training_metrics = result["training"]
        row = {
            "seed": seed,
            "checkpoint_path": str(checkpoint_path),
            "summary_output_path": str(summary_output_path),
            "summary_csv_output_path": str(summary_csv_output_path),
            "trajectory_output_path": str(trajectory_output_path),
            "final_total_assets": td3_metrics["final_total_assets"],
            "cumulative_return": td3_metrics["cumulative_return"],
            "annualized_return": td3_metrics["annualized_return"],
            "total_gas_cost": td3_metrics["total_gas_cost"],
            "total_turnover_assets": td3_metrics["total_turnover_assets"],
            "total_turnover_bips": td3_metrics["total_turnover_bips"],
            "number_of_reallocations": td3_metrics["number_of_reallocations"],
            "material_reallocation_steps": td3_metrics["material_reallocation_steps"],
            "target_change_steps": td3_metrics["target_change_steps"],
            "zero_turnover_rebalance_steps": td3_metrics["zero_turnover_rebalance_steps"],
            "number_of_liquidity_constrained_steps": td3_metrics[
                "number_of_liquidity_constrained_steps"
            ],
            "total_constrained_deallocation_assets": td3_metrics[
                "total_constrained_deallocation_assets"
            ],
            "max_drawdown": td3_metrics["max_drawdown"],
            "sharpe_like_ratio": td3_metrics["sharpe_like_ratio"],
            "best_validation_policy_loss": training_metrics["best_validation_policy_loss"],
            "final_validation_policy_loss": training_metrics["final_validation_policy_loss"],
        }
        per_seed_rows.append(row)
        per_seed_policies[str(seed)] = {
            "artifacts": {
                "checkpoint_path": str(checkpoint_path),
                "evaluation_summary_path": str(summary_output_path),
                "evaluation_summary_csv_path": str(summary_csv_output_path),
                "trajectory_path": str(trajectory_output_path),
            },
            "td3_bc_metrics": dict(td3_metrics),
            "training": {
                "best_validation_policy_loss": training_metrics["best_validation_policy_loss"],
                "final_validation_policy_loss": training_metrics["final_validation_policy_loss"],
                "final_training_metrics": training_metrics["final_training_metrics"],
                "save_best_only": training_metrics["save_best_only"],
            },
        }

    aggregate_statistics = build_aggregate_statistics(per_seed_rows)
    aggregate_payload = {
        "metadata": {
            "dataset_path": str(Path(dataset_path)),
            "transitions_path": str(shared_transitions_path),
            "output_dir": str(output_root),
            "seeds": list(seeds),
            "policy_name": policy_name,
            "initial_setup": initial_setup,
            "initial_total_assets": initial_total_assets,
            "epochs": epochs,
            "batch_size": batch_size,
            "eval_every": eval_every,
            "save_best_only": save_best_only,
            "volatility_penalty_rate": volatility_penalty_rate,
            "volatility_window_steps": volatility_window_steps,
            "rebalance_materiality_bips": rebalance_materiality_bips,
            "include_ts_external_policies": include_ts_external_policies,
        },
        "per_seed": per_seed_policies,
        "td3_bc_per_seed_rows": per_seed_rows,
        "td3_bc_aggregate_statistics": aggregate_statistics,
    }

    aggregate_json_path = aggregate_dir / "multi_seed_summary.json"
    aggregate_csv_path = aggregate_dir / "multi_seed_summary.csv"
    write_json(aggregate_json_path, aggregate_payload)
    write_aggregate_csv(
        aggregate_csv_path,
        per_seed_rows=per_seed_rows,
        aggregate_statistics=aggregate_statistics,
    )
    print(f"\nSaved multi-seed JSON summary to {aggregate_json_path}")
    print(f"Saved multi-seed CSV summary to {aggregate_csv_path}")
    return {
        "aggregate_json_path": str(aggregate_json_path),
        "aggregate_csv_path": str(aggregate_csv_path),
        "payload": aggregate_payload,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seeds",
        default=",".join(str(seed) for seed in DEFAULT_SEEDS),
        help="Comma-separated non-negative integer seeds, for example '1,2,3,4,5'.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help="Root directory for per-seed and aggregate multi-seed artifacts.",
    )
    parser.add_argument(
        "--dataset-path",
        default="python/data/raw/morpho_market_dataset.json",
        help="Path to the historical Morpho market dataset JSON.",
    )
    parser.add_argument(
        "--transitions-path",
        default="",
        help=(
            "Optional shared transition dataset path. Defaults to "
            "<output-dir>/shared/morpho_market_transitions.json."
        ),
    )
    parser.add_argument(
        "--policy",
        choices=("equal_weight", "yield_chasing", "no_op"),
        default="yield_chasing",
        help="Behavior policy used when generating transitions.",
    )
    parser.add_argument(
        "--initial-setup",
        choices=("equal_weight", "all_idle", "custom"),
        default="equal_weight",
        help="Initial portfolio setup before the first simulated step.",
    )
    parser.add_argument(
        "--custom-initial-weights-json",
        default="",
        help="JSON object of market->weight_bips used when --initial-setup custom.",
    )
    parser.add_argument(
        "--initial-total-assets",
        default=DEFAULT_INITIAL_TOTAL_ASSETS,
        help="Initial simulated vault asset balance in raw asset base units.",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--save-best-only", action="store_true")
    parser.add_argument("--volatility-penalty-rate", default="0")
    parser.add_argument("--volatility-window-steps", type=int, default=24)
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
        help="Disable TS static and rule-based policies for faster debugging.",
    )
    parser.set_defaults(include_ts_external_policies=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_td3bc_multi_seed(
        seeds=parse_seed_list(args.seeds),
        output_dir=args.output_dir,
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path or None,
        policy_name=args.policy,
        initial_setup=args.initial_setup,
        custom_initial_weights_json=args.custom_initial_weights_json,
        initial_total_assets=args.initial_total_assets,
        epochs=args.epochs,
        volatility_penalty_rate=args.volatility_penalty_rate,
        volatility_window_steps=args.volatility_window_steps,
        rebalance_materiality_bips=args.rebalance_materiality_bips,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        save_best_only=args.save_best_only,
        include_ts_external_policies=args.include_ts_external_policies,
    )


if __name__ == "__main__":
    main()
