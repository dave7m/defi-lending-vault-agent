from __future__ import annotations

"""Evaluate canonical policies on rolling 7-day held-out test windows."""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any, Iterable, Mapping, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from .backtest import (
    BacktestArtifacts,
    EVALUATION_SUMMARY_FIELDNAMES,
    describe_market_dataset,
    run_backtest,
)
from .dataset import load_gas_price_series_from_market_dataset, load_transition_records
from .evaluation import build_evaluation_policies
from .ml_dataset import chronological_split_transitions
from .policies import build_baseline_policies
from .policy_runtime import normalize_market_id
from .simulator import MarketDrivenVaultSimulator, load_market_timeline
from .types import (
    DEFAULT_INITIAL_TOTAL_ASSETS,
    GasModelConfig,
    KNOWN_MARKET_IDS,
    RewardConfig,
)

SECONDS_PER_DAY = 24 * 60 * 60
HOURS_PER_DAY = 24
DEFAULT_OUTPUT_DIR = Path("python/data/processed/rolling_windows")
DEFAULT_DATASET_PATH = Path("python/data/raw/morpho_market_dataset.json")
DEFAULT_TRANSITIONS_PATH = Path("python/data/processed/morpho_market_transitions.json")
DEFAULT_CHECKPOINT_PATH = Path("python/data/processed/td3bc_policy.pt")

CANONICAL_POLICY_ORDER = (
    "td3_bc",
    "no_op",
    "ts_static_equal",
    "ts_static_tvl",
    "ts_rule_apy",
    "ts_rule_apy_tvl",
)

ROLLING_RESULT_FIELDNAMES = [
    "window_index",
    "window_start_timestamp",
    "window_end_timestamp",
    "window_start_iso",
    "window_end_iso",
    *EVALUATION_SUMMARY_FIELDNAMES,
]

ROLLING_SUMMARY_FIELDNAMES = [
    "policy_name",
    "num_windows",
    "mean_cumulative_return",
    "median_cumulative_return",
    "std_cumulative_return",
    "min_cumulative_return",
    "max_cumulative_return",
    "mean_annualized_return",
    "median_annualized_return",
    "std_annualized_return",
    "min_annualized_return",
    "max_annualized_return",
    "mean_total_turnover_bips",
    "mean_number_of_reallocations",
    "mean_liquidity_constrained_steps",
    "total_windows_won_by_cumulative_return",
]

PAIRWISE_FIELDNAMES = [
    "window_index",
    "window_start_iso",
    "window_end_iso",
    "td3_bc_cumulative_return",
    "ts_rule_apy_cumulative_return",
    "return_difference_td3_bc_minus_ts_rule_apy",
    "td3_bc_annualized_return",
    "ts_rule_apy_annualized_return",
    "annualized_difference_td3_bc_minus_ts_rule_apy",
    "td3_bc_wins",
    "ts_rule_apy_wins",
]


@dataclass(frozen=True)
class RollingWindow:
    index: int
    start_timestamp: int
    end_timestamp: int
    timeline: list[Any]


@dataclass(frozen=True)
class RollingWindowOutputs:
    output_dir: Path
    result_csv_path: Path
    summary_csv_path: Path
    pairwise_csv_path: Path
    metadata_json_path: Path
    figure_paths: list[Path]


def iso_timestamp(timestamp: int) -> str:
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat()


def parse_policy_filter(raw: str) -> list[str] | None:
    if not raw.strip():
        return None
    policies = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
    if not policies:
        raise ValueError("--policies must contain at least one policy name when provided")
    return policies


def order_policy_names(policy_names: Iterable[str]) -> list[str]:
    names = list(policy_names)
    rank = {name: index for index, name in enumerate(CANONICAL_POLICY_ORDER)}
    return sorted(names, key=lambda name: (rank.get(name, len(rank)), name))


def build_policy_set(
    *,
    checkpoint_path: str | Path,
    initial_total_assets: str,
    include_ts_external_policies: bool,
    policy_filter: Sequence[str] | None,
):
    policies = build_evaluation_policies(
        checkpoint_path=checkpoint_path,
        initial_total_assets=initial_total_assets,
        include_ts_external_policies=include_ts_external_policies,
    )
    if policy_filter is not None:
        missing = [policy for policy in policy_filter if policy not in policies]
        if missing:
            internal_baselines = build_baseline_policies()
            for policy_name in missing:
                if policy_name in internal_baselines:
                    policies[policy_name] = internal_baselines[policy_name]
        still_missing = [policy for policy in policy_filter if policy not in policies]
        if still_missing:
            raise ValueError(
                "requested policies are not available: " + ", ".join(still_missing)
            )
        return {policy_name: policies[policy_name] for policy_name in policy_filter}

    return {policy_name: policies[policy_name] for policy_name in order_policy_names(policies)}


def close_policy_resources(policies: Mapping[str, object]) -> None:
    seen: set[int] = set()
    for policy in policies.values():
        close = getattr(policy, "close", None)
        if close is None:
            continue
        identity = id(close)
        if identity in seen:
            continue
        seen.add(identity)
        close()


def build_held_out_rolling_windows(
    *,
    dataset_path: str | Path,
    transitions_path: str | Path,
    market_ids: Sequence[str],
    window_days: int,
    step_days: int,
) -> tuple[list[RollingWindow], dict[str, Any]]:
    if window_days <= 0:
        raise ValueError("window_days must be positive")
    if step_days <= 0:
        raise ValueError("step_days must be positive")

    timeline = load_market_timeline(dataset_path, market_ids=market_ids)
    payload = load_transition_records(transitions_path)
    _, _, test_transitions = chronological_split_transitions(payload)
    if not test_transitions:
        raise ValueError("test split is empty")

    sorted_test_transitions = sorted(
        test_transitions,
        key=lambda transition: int(transition["timestamp"]),
    )
    window_transitions = window_days * HOURS_PER_DAY
    step_transitions = step_days * HOURS_PER_DAY
    if len(sorted_test_transitions) < window_transitions:
        raise ValueError(
            "held-out test split is shorter than the requested rolling window: "
            f"{len(sorted_test_transitions)} transitions < {window_transitions}"
        )

    timeline_by_timestamp = {timestep.timestamp: timestep for timestep in timeline}
    windows: list[RollingWindow] = []
    for start_offset in range(
        0,
        len(sorted_test_transitions) - window_transitions + 1,
        step_transitions,
    ):
        window_slice = sorted_test_transitions[
            start_offset : start_offset + window_transitions
        ]
        start_timestamp = int(window_slice[0]["timestamp"])
        end_timestamp = int(window_slice[-1]["next_timestamp"])
        expected_timestamps = [
            int(transition["timestamp"]) for transition in window_slice
        ]
        expected_timestamps.append(end_timestamp)
        window_timeline = [
            timeline_by_timestamp[timestamp] for timestamp in expected_timestamps
        ]
        windows.append(
            RollingWindow(
                index=len(windows),
                start_timestamp=start_timestamp,
                end_timestamp=end_timestamp,
                timeline=window_timeline,
            )
        )

    metadata = {
        "test_window": {
            "start_timestamp": int(sorted_test_transitions[0]["timestamp"]),
            "end_timestamp": int(sorted_test_transitions[-1]["next_timestamp"]),
            "start_iso": iso_timestamp(int(sorted_test_transitions[0]["timestamp"])),
            "end_iso": iso_timestamp(int(sorted_test_transitions[-1]["next_timestamp"])),
            "num_transitions": len(sorted_test_transitions),
        },
        "rolling_window": {
            "window_days": window_days,
            "step_days": step_days,
            "window_transitions": window_transitions,
            "step_transitions": step_transitions,
            "num_windows": len(windows),
        },
    }
    return windows, metadata


def run_rolling_window_evaluation(
    *,
    dataset_path: str | Path = DEFAULT_DATASET_PATH,
    transitions_path: str | Path = DEFAULT_TRANSITIONS_PATH,
    checkpoint_path: str | Path = DEFAULT_CHECKPOINT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    window_days: int = 7,
    step_days: int = 1,
    initial_total_assets: str = DEFAULT_INITIAL_TOTAL_ASSETS,
    rebalance_materiality_bips: int = 10,
    volatility_penalty_rate: str = "0",
    volatility_window_steps: int = 24,
    include_ts_external_policies: bool = True,
    policy_filter: Sequence[str] | None = None,
) -> RollingWindowOutputs:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    reward_config = RewardConfig(
        volatility_penalty_rate=Decimal(volatility_penalty_rate),
        volatility_window_steps=volatility_window_steps,
        rebalance_materiality_bips=rebalance_materiality_bips,
    )
    market_ids = tuple(normalize_market_id(market_id) for market_id in KNOWN_MARKET_IDS)
    policies = build_policy_set(
        checkpoint_path=checkpoint_path,
        initial_total_assets=initial_total_assets,
        include_ts_external_policies=include_ts_external_policies,
        policy_filter=policy_filter,
    )
    gas_price_by_timestamp = load_gas_price_series_from_market_dataset(dataset_path)
    windows, window_metadata = build_held_out_rolling_windows(
        dataset_path=dataset_path,
        transitions_path=transitions_path,
        market_ids=market_ids,
        window_days=window_days,
        step_days=step_days,
    )

    rows: list[dict[str, Any]] = []
    artifacts_by_window: dict[int, dict[str, BacktestArtifacts]] = {}
    try:
        for window in windows:
            window_results: dict[str, BacktestArtifacts] = {}
            for policy_name, policy in policies.items():
                simulator = MarketDrivenVaultSimulator(
                    timeline=window.timeline,
                    market_ids=market_ids,
                    initial_total_assets=initial_total_assets,
                    gas_model=(
                        GasModelConfig(gas_price_by_timestamp=gas_price_by_timestamp)
                        if gas_price_by_timestamp
                        else None
                    ),
                    reward_config=reward_config,
                )
                artifact = run_backtest(
                    simulator,
                    policy,
                    policy_name=policy_name,
                    initial_total_assets=initial_total_assets,
                )
                window_results[policy_name] = artifact
                rows.append(
                    {
                        "window_index": window.index,
                        "window_start_timestamp": window.start_timestamp,
                        "window_end_timestamp": window.end_timestamp,
                        "window_start_iso": iso_timestamp(window.start_timestamp),
                        "window_end_iso": iso_timestamp(window.end_timestamp),
                        **artifact.metrics,
                    }
                )
            artifacts_by_window[window.index] = window_results
    finally:
        close_policy_resources(policies)

    summary_rows = build_summary_rows(rows)
    pairwise_rows = build_td3bc_vs_ts_rule_apy_rows(rows)

    result_csv_path = output_path / "rolling_window_results.csv"
    summary_csv_path = output_path / "rolling_window_summary.csv"
    pairwise_csv_path = output_path / "rolling_window_td3bc_vs_ts_rule_apy.csv"
    metadata_json_path = output_path / "rolling_window_metadata.json"

    write_csv(result_csv_path, ROLLING_RESULT_FIELDNAMES, rows)
    write_csv(summary_csv_path, ROLLING_SUMMARY_FIELDNAMES, summary_rows)
    write_csv(pairwise_csv_path, PAIRWISE_FIELDNAMES, pairwise_rows)
    write_metadata_json(
        metadata_json_path,
        dataset_path=dataset_path,
        transitions_path=transitions_path,
        checkpoint_path=checkpoint_path,
        initial_total_assets=initial_total_assets,
        policies=tuple(policies.keys()),
        reward_config=reward_config,
        include_ts_external_policies=include_ts_external_policies,
        policy_filter=policy_filter,
        window_metadata=window_metadata,
    )
    figure_paths = generate_figures(output_path, rows, pairwise_rows, tuple(policies.keys()))

    return RollingWindowOutputs(
        output_dir=output_path,
        result_csv_path=result_csv_path,
        summary_csv_path=summary_csv_path,
        pairwise_csv_path=pairwise_csv_path,
        metadata_json_path=metadata_json_path,
        figure_paths=figure_paths,
    )


def build_summary_rows(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows_by_policy: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        rows_by_policy.setdefault(str(row["policy_name"]), []).append(row)

    winners_by_window: dict[int, str] = {}
    rows_by_window: dict[int, list[Mapping[str, Any]]] = {}
    for row in rows:
        rows_by_window.setdefault(int(row["window_index"]), []).append(row)
    for window_index, window_rows in rows_by_window.items():
        winner = max(
            window_rows,
            key=lambda row: float(row["cumulative_return"]),
        )
        winners_by_window[window_index] = str(winner["policy_name"])

    summary_rows: list[dict[str, Any]] = []
    for policy_name in order_policy_names(rows_by_policy.keys()):
        policy_rows = rows_by_policy[policy_name]
        cumulative_returns = [float(row["cumulative_return"]) for row in policy_rows]
        annualized_returns = [float(row["annualized_return"]) for row in policy_rows]
        total_turnover_bips = [float(row["total_turnover_bips"]) for row in policy_rows]
        reallocations = [float(row["number_of_reallocations"]) for row in policy_rows]
        liquidity_steps = [
            float(row["number_of_liquidity_constrained_steps"])
            for row in policy_rows
        ]
        summary_rows.append(
            {
                "policy_name": policy_name,
                "num_windows": len(policy_rows),
                "mean_cumulative_return": mean(cumulative_returns),
                "median_cumulative_return": median(cumulative_returns),
                "std_cumulative_return": pstdev(cumulative_returns)
                if len(cumulative_returns) > 1
                else 0.0,
                "min_cumulative_return": min(cumulative_returns),
                "max_cumulative_return": max(cumulative_returns),
                "mean_annualized_return": mean(annualized_returns),
                "median_annualized_return": median(annualized_returns),
                "std_annualized_return": pstdev(annualized_returns)
                if len(annualized_returns) > 1
                else 0.0,
                "min_annualized_return": min(annualized_returns),
                "max_annualized_return": max(annualized_returns),
                "mean_total_turnover_bips": mean(total_turnover_bips),
                "mean_number_of_reallocations": mean(reallocations),
                "mean_liquidity_constrained_steps": mean(liquidity_steps),
                "total_windows_won_by_cumulative_return": sum(
                    1
                    for row in policy_rows
                    if winners_by_window[int(row["window_index"])] == policy_name
                ),
            }
        )
    return summary_rows


def build_td3bc_vs_ts_rule_apy_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    rows_by_window_policy: dict[tuple[int, str], Mapping[str, Any]] = {
        (int(row["window_index"]), str(row["policy_name"])): row for row in rows
    }
    window_indices = sorted({int(row["window_index"]) for row in rows})
    pairwise_rows: list[dict[str, Any]] = []
    for window_index in window_indices:
        td3_row = rows_by_window_policy.get((window_index, "td3_bc"))
        apy_row = rows_by_window_policy.get((window_index, "ts_rule_apy"))
        if td3_row is None or apy_row is None:
            continue
        td3_return = float(td3_row["cumulative_return"])
        apy_return = float(apy_row["cumulative_return"])
        td3_annualized = float(td3_row["annualized_return"])
        apy_annualized = float(apy_row["annualized_return"])
        pairwise_rows.append(
            {
                "window_index": window_index,
                "window_start_iso": td3_row["window_start_iso"],
                "window_end_iso": td3_row["window_end_iso"],
                "td3_bc_cumulative_return": td3_return,
                "ts_rule_apy_cumulative_return": apy_return,
                "return_difference_td3_bc_minus_ts_rule_apy": td3_return - apy_return,
                "td3_bc_annualized_return": td3_annualized,
                "ts_rule_apy_annualized_return": apy_annualized,
                "annualized_difference_td3_bc_minus_ts_rule_apy": (
                    td3_annualized - apy_annualized
                ),
                "td3_bc_wins": td3_return > apy_return,
                "ts_rule_apy_wins": apy_return > td3_return,
            }
        )
    return pairwise_rows


def write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({fieldname: row.get(fieldname, "") for fieldname in fieldnames})


def write_metadata_json(
    path: Path,
    *,
    dataset_path: str | Path,
    transitions_path: str | Path,
    checkpoint_path: str | Path,
    initial_total_assets: str,
    policies: Sequence[str],
    reward_config: RewardConfig,
    include_ts_external_policies: bool,
    policy_filter: Sequence[str] | None,
    window_metadata: Mapping[str, Any],
) -> None:
    metadata = {
        **describe_market_dataset(dataset_path),
        "dataset_path": str(Path(dataset_path)),
        "checkpoint_path": str(Path(checkpoint_path)),
        "transitions_path": str(Path(transitions_path)),
        "initial_total_assets": initial_total_assets,
        "simulator_core": "MarketDrivenVaultSimulator",
        "policy_set": list(policies),
        "external_policy_mode": "enabled" if include_ts_external_policies else "disabled",
        "policy_filter": list(policy_filter) if policy_filter is not None else None,
        "reward_config": {
            "volatility_penalty_rate": str(reward_config.volatility_penalty_rate),
            "volatility_window_steps": reward_config.volatility_window_steps,
            "rebalance_materiality_bips": reward_config.rebalance_materiality_bips,
        },
        **dict(window_metadata),
        "interpretation_note": (
            "Rolling windows overlap and are intended as a descriptive start-date "
            "sensitivity check, not as independent statistical samples. TD3-BC is "
            "not retrained per window; the same checkpoint is replayed on every "
            "held-out window."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def parse_iso_datetime(value: Any) -> datetime:
    return datetime.fromisoformat(str(value))


def rows_for_policy(
    rows: Sequence[Mapping[str, Any]],
    policy_name: str,
) -> list[Mapping[str, Any]]:
    return [
        row for row in rows
        if str(row["policy_name"]) == policy_name
    ]


def save_line_plot(
    *,
    output_path: Path,
    title: str,
    ylabel: str,
    series_by_policy: Mapping[str, tuple[list[datetime], list[float]]],
    horizontal_zero: bool = False,
) -> None:
    figure, axis = plt.subplots(figsize=(12, 6))
    for policy_name, (timestamps, values) in series_by_policy.items():
        axis.plot(timestamps, values, marker="o", label=policy_name)
    if horizontal_zero:
        axis.axhline(0.0, color="black", linewidth=1, linestyle="--")
    axis.set_title(title)
    axis.set_xlabel("Rolling window start")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    if len(series_by_policy) > 1:
        axis.legend(loc="best", fontsize="small")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def generate_figures(
    output_dir: Path,
    rows: Sequence[Mapping[str, Any]],
    pairwise_rows: Sequence[Mapping[str, Any]],
    policies: Sequence[str],
) -> list[Path]:
    figure_paths: list[Path] = []

    cumulative_return_path = output_dir / "rolling_7d_cumulative_return_by_strategy.png"
    save_line_plot(
        output_path=cumulative_return_path,
        title="Rolling 7-Day Cumulative Return by Strategy",
        ylabel="7-day cumulative return",
        series_by_policy={
            policy_name: (
                [parse_iso_datetime(row["window_start_iso"]) for row in rows_for_policy(rows, policy_name)],
                [float(row["cumulative_return"]) for row in rows_for_policy(rows, policy_name)],
            )
            for policy_name in policies
        },
    )
    figure_paths.append(cumulative_return_path)

    annualized_return_path = output_dir / "rolling_7d_annualized_return_by_strategy.png"
    save_line_plot(
        output_path=annualized_return_path,
        title="Rolling 7-Day Annualized Return by Strategy",
        ylabel="Annualized return",
        series_by_policy={
            policy_name: (
                [parse_iso_datetime(row["window_start_iso"]) for row in rows_for_policy(rows, policy_name)],
                [float(row["annualized_return"]) for row in rows_for_policy(rows, policy_name)],
            )
            for policy_name in policies
        },
    )
    figure_paths.append(annualized_return_path)

    pairwise_path = output_dir / "rolling_7d_td3bc_minus_apy_return_difference.png"
    if pairwise_rows:
        save_line_plot(
            output_path=pairwise_path,
            title="Rolling 7-Day Return Difference: TD3-BC minus ts_rule_apy",
            ylabel="Cumulative return difference",
            series_by_policy={
                "td3_bc - ts_rule_apy": (
                    [parse_iso_datetime(row["window_start_iso"]) for row in pairwise_rows],
                    [
                        float(row["return_difference_td3_bc_minus_ts_rule_apy"])
                        for row in pairwise_rows
                    ],
                )
            },
            horizontal_zero=True,
        )
        figure_paths.append(pairwise_path)

    boxplot_path = output_dir / "rolling_7d_return_boxplot_by_strategy.png"
    figure, axis = plt.subplots(figsize=(12, 6))
    boxplot_values = [
        [float(row["cumulative_return"]) for row in rows_for_policy(rows, policy_name)]
        for policy_name in policies
    ]
    axis.boxplot(boxplot_values, tick_labels=list(policies))
    axis.set_title("Rolling 7-Day Cumulative Return Distribution by Strategy")
    axis.set_xlabel("Strategy")
    axis.set_ylabel("7-day cumulative return")
    axis.grid(True, axis="y", alpha=0.3)
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    figure.savefig(boxplot_path, dpi=180)
    plt.close(figure)
    figure_paths.append(boxplot_path)

    reallocations_path = output_dir / "rolling_7d_reallocation_count_by_strategy.png"
    save_line_plot(
        output_path=reallocations_path,
        title="Rolling 7-Day Material Reallocation Count by Strategy",
        ylabel="Material reallocations",
        series_by_policy={
            policy_name: (
                [parse_iso_datetime(row["window_start_iso"]) for row in rows_for_policy(rows, policy_name)],
                [
                    float(row["material_reallocation_steps"])
                    for row in rows_for_policy(rows, policy_name)
                ],
            )
            for policy_name in policies
        },
    )
    figure_paths.append(reallocations_path)

    liquidity_path = output_dir / "rolling_7d_liquidity_constrained_steps_by_strategy.png"
    save_line_plot(
        output_path=liquidity_path,
        title="Rolling 7-Day Liquidity-Constrained Steps by Strategy",
        ylabel="Liquidity-constrained steps",
        series_by_policy={
            policy_name: (
                [parse_iso_datetime(row["window_start_iso"]) for row in rows_for_policy(rows, policy_name)],
                [
                    float(row["number_of_liquidity_constrained_steps"])
                    for row in rows_for_policy(rows, policy_name)
                ],
            )
            for policy_name in policies
        },
    )
    figure_paths.append(liquidity_path)

    return figure_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-path", default=str(DEFAULT_DATASET_PATH))
    parser.add_argument("--transitions-path", default=str(DEFAULT_TRANSITIONS_PATH))
    parser.add_argument("--checkpoint-path", default=str(DEFAULT_CHECKPOINT_PATH))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--window-days", type=int, default=7)
    parser.add_argument("--step-days", type=int, default=1)
    parser.add_argument("--initial-total-assets", default=DEFAULT_INITIAL_TOTAL_ASSETS)
    parser.add_argument("--rebalance-materiality-bips", type=int, default=10)
    parser.add_argument("--volatility-penalty-rate", default="0")
    parser.add_argument("--volatility-window-steps", type=int, default=24)
    parser.add_argument(
        "--exclude-ts-external-policies",
        action="store_true",
        help="Debug option: evaluate only Python policies from the canonical set.",
    )
    parser.add_argument(
        "--policies",
        default="",
        help=(
            "Optional comma-separated policy filter. Defaults to the canonical "
            "report-facing policy set; internal baselines such as equal_weight "
            "are only included when explicitly requested."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_rolling_window_evaluation(
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path,
        checkpoint_path=args.checkpoint_path,
        output_dir=args.output_dir,
        window_days=args.window_days,
        step_days=args.step_days,
        initial_total_assets=args.initial_total_assets,
        rebalance_materiality_bips=args.rebalance_materiality_bips,
        volatility_penalty_rate=args.volatility_penalty_rate,
        volatility_window_steps=args.volatility_window_steps,
        include_ts_external_policies=not args.exclude_ts_external_policies,
        policy_filter=parse_policy_filter(args.policies),
    )
    print(f"Saved rolling-window results to {outputs.result_csv_path}")
    print(f"Saved rolling-window summary to {outputs.summary_csv_path}")
    print(f"Saved TD3-BC vs ts_rule_apy comparison to {outputs.pairwise_csv_path}")
    print(f"Saved rolling-window metadata to {outputs.metadata_json_path}")
    print("Generated rolling-window figures:")
    for figure_path in outputs.figure_paths:
        print(f"- {figure_path}")


if __name__ == "__main__":
    main()
