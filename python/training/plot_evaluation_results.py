from __future__ import annotations

"""Generate report-ready plots from canonical Python evaluation artifacts."""

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable, Sequence

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

os.environ.setdefault("MPLCONFIGDIR", str(Path(os.environ.get("TMPDIR", "/tmp")) / "matplotlib"))

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

CANONICAL_POLICY_ORDER = (
    "td3_bc",
    "no_op",
    "ts_static_equal",
    "ts_static_tvl",
    "ts_rule_apy",
    "ts_rule_apy_tvl",
)

DEFAULT_EVALUATION_DIR = Path("python/data/processed")
DEFAULT_PLOTS_DIRNAME = "plots"
USDC_BASE_UNITS = 1_000_000.0
POLICY_DISPLAY_LABELS = {
    "td3_bc": "TD3-BC",
    "no_op": "No-op",
    "noop": "No-op",
    "ts_rule_apy": "APY rule",
    "rule_apy": "APY rule",
    "ts_rule_apy_tvl": "APY–TVL rule",
    "rule_apy_tvl": "APY–TVL rule",
    "ts_static_equal": "Static equal",
    "static_equal": "Static equal",
    "ts_static_tvl": "Static TVL",
    "static_tvl": "Static TVL",
}


@dataclass(frozen=True)
class PolicyTrajectory:
    policy_name: str
    rows: list[dict[str, str]]
    path: Path


@dataclass(frozen=True)
class EvaluationArtifacts:
    summary: dict[str, Any]
    trajectories: dict[str, PolicyTrajectory]
    output_dir: Path


def parse_policy_filter(raw: str) -> list[str] | None:
    if not raw.strip():
        return None
    policies = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
    if not policies:
        raise ValueError("--policies must contain at least one policy name when provided")
    return policies


def trajectory_filename_for_policy(policy_name: str) -> str:
    safe_name = "".join(
        character if character.isalnum() or character == "_" else "_"
        for character in policy_name
    ).strip("_")
    if not safe_name:
        raise ValueError("policy name does not produce a safe trajectory filename")
    return f"trajectory_{safe_name}.csv"


def display_policy_label(policy_id: str) -> str:
    return POLICY_DISPLAY_LABELS.get(policy_id, policy_id.removeprefix("ts_"))


def load_evaluation_artifacts(
    *,
    evaluation_dir: Path,
    summary_path: Path | None,
    trajectory_dir: Path | None,
    output_dir: Path | None,
    policy_filter: Sequence[str] | None,
) -> EvaluationArtifacts:
    resolved_summary_path = summary_path or evaluation_dir / "evaluation_summary.json"
    if not resolved_summary_path.exists():
        raise FileNotFoundError(f"evaluation summary not found: {resolved_summary_path}")

    with resolved_summary_path.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    policies_payload = summary.get("policies", {})
    if not isinstance(policies_payload, dict) or not policies_payload:
        raise ValueError(f"evaluation summary has no policies: {resolved_summary_path}")

    available_policy_names = order_policy_names(policies_payload.keys())
    selected_policy_names = (
        [policy for policy in available_policy_names if policy in set(policy_filter)]
        if policy_filter is not None
        else [policy for policy in CANONICAL_POLICY_ORDER if policy in policies_payload]
    )
    missing_filters = (
        [policy for policy in policy_filter if policy not in policies_payload]
        if policy_filter is not None
        else []
    )
    if missing_filters:
        raise ValueError(f"requested policies are absent from summary: {', '.join(missing_filters)}")
    if not selected_policy_names:
        selected_policy_names = available_policy_names

    resolved_trajectory_dir = trajectory_dir or evaluation_dir / "trajectories"
    trajectory_paths = resolve_trajectory_paths(
        summary=summary,
        trajectory_dir=resolved_trajectory_dir,
        policy_names=selected_policy_names,
    )
    trajectories = {
        policy_name: load_policy_trajectory(policy_name, trajectory_paths[policy_name])
        for policy_name in selected_policy_names
    }

    resolved_output_dir = output_dir or evaluation_dir / DEFAULT_PLOTS_DIRNAME
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    return EvaluationArtifacts(
        summary=summary,
        trajectories=trajectories,
        output_dir=resolved_output_dir,
    )


def order_policy_names(policy_names: Iterable[str]) -> list[str]:
    names = list(policy_names)
    canonical_rank = {name: index for index, name in enumerate(CANONICAL_POLICY_ORDER)}
    return sorted(names, key=lambda name: (canonical_rank.get(name, len(canonical_rank)), name))


def resolve_trajectory_paths(
    *,
    summary: dict[str, Any],
    trajectory_dir: Path,
    policy_names: Sequence[str],
) -> dict[str, Path]:
    metadata = summary.get("metadata", {})
    raw_paths = metadata.get("trajectory_paths", {}) if isinstance(metadata, dict) else {}
    if not isinstance(raw_paths, dict):
        raw_paths = {}

    resolved_paths: dict[str, Path] = {}
    missing: list[str] = []
    for policy_name in policy_names:
        raw_path = raw_paths.get(policy_name)
        path = Path(raw_path) if isinstance(raw_path, str) and raw_path else (
            trajectory_dir / trajectory_filename_for_policy(policy_name)
        )
        if not path.exists():
            missing.append(f"{policy_name} -> {path}")
        resolved_paths[policy_name] = path

    if missing:
        raise FileNotFoundError(
            "missing trajectory CSVs:\n" + "\n".join(f"- {item}" for item in missing)
        )
    return resolved_paths


def load_policy_trajectory(policy_name: str, path: Path) -> PolicyTrajectory:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"trajectory is empty for {policy_name}: {path}")
    return PolicyTrajectory(policy_name=policy_name, rows=rows, path=path)


def row_float(row: dict[str, str], column: str, default: float = 0.0) -> float:
    value = row.get(column, "")
    if value == "":
        return default
    return float(value)


def raw_usdc_to_usdc(value: float) -> float:
    return value / USDC_BASE_UNITS


def row_usdc(row: dict[str, str], column: str, default: float = 0.0) -> float:
    return raw_usdc_to_usdc(row_float(row, column, default))


def row_bool(row: dict[str, str], column: str) -> bool:
    return str(row.get(column, "")).strip().lower() == "true"


def row_times(rows: Sequence[dict[str, str]]) -> list[datetime]:
    return [
        datetime.fromtimestamp(int(float(row["timestamp"])), tz=UTC)
        for row in rows
    ]


def save_line_plot(
    *,
    output_path: Path,
    title: str,
    ylabel: str,
    series_by_policy: dict[str, tuple[list[datetime], list[float]]],
) -> None:
    figure, axis = plt.subplots(figsize=(12, 6))
    for policy_name, (timestamps, values) in series_by_policy.items():
        axis.plot(timestamps, values, label=display_policy_label(policy_name))
    axis.set_title(title)
    axis.set_xlabel("Time")
    axis.set_ylabel(ylabel)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="best", fontsize="small")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def plot_equity_curves(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "equity_curves.png"
    save_line_plot(
        output_path=output_path,
        title="Portfolio Value by Strategy (USDC)",
        ylabel="Total assets (USDC)",
        series_by_policy={
            policy_name: (
                row_times(trajectory.rows),
                [row_usdc(row, "total_assets") for row in trajectory.rows],
            )
            for policy_name, trajectory in artifacts.trajectories.items()
        },
    )
    return output_path


def plot_cumulative_gas(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "cumulative_gas_by_strategy.png"
    save_line_plot(
        output_path=output_path,
        title="Cumulative Gas Cost by Strategy (USDC)",
        ylabel="Cumulative gas cost (USDC)",
        series_by_policy={
            policy_name: (
                row_times(trajectory.rows),
                cumulative(row_usdc(row, "gas_cost") for row in trajectory.rows),
            )
            for policy_name, trajectory in artifacts.trajectories.items()
        },
    )
    return output_path


def plot_cumulative_turnover(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "cumulative_turnover_by_strategy.png"
    save_line_plot(
        output_path=output_path,
        title="Cumulative Turnover by Strategy",
        ylabel="Cumulative turnover (bips)",
        series_by_policy={
            policy_name: (
                row_times(trajectory.rows),
                cumulative(row_float(row, "turnover_bips") for row in trajectory.rows),
            )
            for policy_name, trajectory in artifacts.trajectories.items()
        },
    )
    return output_path


def plot_cumulative_turnover_usdc(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "cumulative_turnover_usdc_by_strategy.png"
    save_line_plot(
        output_path=output_path,
        title="Cumulative Turnover by Strategy (USDC)",
        ylabel="Cumulative turnover (USDC)",
        series_by_policy={
            policy_name: (
                row_times(trajectory.rows),
                cumulative(row_usdc(row, "turnover_assets") for row in trajectory.rows),
            )
            for policy_name, trajectory in artifacts.trajectories.items()
        },
    )
    return output_path


def plot_material_reallocation_counts(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "material_reallocation_counts_by_strategy.png"
    save_line_plot(
        output_path=output_path,
        title="Cumulative Material Reallocations by Strategy",
        ylabel="Cumulative material reallocations",
        series_by_policy={
            policy_name: (
                row_times(trajectory.rows),
                cumulative(1.0 if row_bool(row, "material_reallocation") else 0.0 for row in trajectory.rows),
            )
            for policy_name, trajectory in artifacts.trajectories.items()
        },
    )
    return output_path


def plot_reward_curves(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "reward_curves_by_strategy.png"
    save_line_plot(
        output_path=output_path,
        title="Cumulative Reward by Strategy (USDC)",
        ylabel="Cumulative reward (USDC)",
        series_by_policy={
            policy_name: (
                row_times(trajectory.rows),
                [row_usdc(row, "cumulative_reward") for row in trajectory.rows],
            )
            for policy_name, trajectory in artifacts.trajectories.items()
        },
    )
    return output_path


def plot_utility_summary(artifacts: EvaluationArtifacts) -> Path:
    output_path = artifacts.output_dir / "utility_summary.png"
    policies = list(artifacts.trajectories.keys())
    display_labels = [display_policy_label(policy_name) for policy_name in policies]
    policy_metrics = artifacts.summary.get("policies", {})
    values = [
        raw_usdc_to_usdc(float(policy_metrics.get(policy_name, {}).get("mean_hourly_reward", 0.0)))
        for policy_name in policies
    ]

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.bar(display_labels, values)
    axis.set_title("Mean Hourly Reward by Strategy (USDC)")
    axis.set_xlabel("Strategy")
    axis.set_ylabel("Mean hourly reward (USDC)")
    axis.grid(True, axis="y", alpha=0.3)
    axis.tick_params(axis="x", labelrotation=35)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def plot_allocation_weights(artifacts: EvaluationArtifacts) -> list[Path]:
    output_paths: list[Path] = []
    for policy_name, trajectory in artifacts.trajectories.items():
        output_path = artifacts.output_dir / f"allocation_weights_{policy_name}.png"
        plot_policy_allocation_weights(trajectory, output_path)
        output_paths.append(output_path)
    return output_paths

MARKET_LABELS = {
    "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": "cbBTC–USDC",
    "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": "WETH–USDC",
    "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": "yoUSD–USDC",
}

def plot_policy_allocation_weights(trajectory: PolicyTrajectory, output_path: Path) -> None:
    rows = trajectory.rows
    timestamps = row_times(rows)
    weight_columns = allocation_weight_columns(rows[0])
    if not weight_columns:
        raise ValueError(f"no allocation weight columns found for {trajectory.policy_name}")

    values_by_column = [
        [row_float(row, column) for row in rows]
        for column in weight_columns
    ]
    labels = [allocation_label(column) for column in weight_columns]

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.stackplot(timestamps, *values_by_column, labels=labels)
    axis.set_title(f"Allocation Weights: {display_policy_label(trajectory.policy_name)}")
    axis.set_xlabel("Time")
    axis.set_ylabel("Portfolio weight")
    axis.set_ylim(0, 1.02)
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper left", fontsize="small")
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def allocation_weight_columns(row: dict[str, str]) -> list[str]:
    market_columns = [
        column
        for column in row
        if column.endswith("_weight")
        and column != "idle_weight"
        and not column.endswith("_target_weight")
    ]
    return ["idle_weight", *market_columns] if "idle_weight" in row else market_columns


def allocation_label(column: str) -> str:
    if column == "idle_weight":
        return "idle"
    market_id = column.removesuffix("_weight")
    return MARKET_LABELS.get(market_id, market_id)


def cumulative(values: Iterable[float]) -> list[float]:
    total = 0.0
    output: list[float] = []
    for value in values:
        total += value
        output.append(total)
    return output


def generate_plots(artifacts: EvaluationArtifacts) -> list[Path]:
    output_paths = [
        plot_equity_curves(artifacts),
        plot_cumulative_gas(artifacts),
        plot_cumulative_turnover(artifacts),
        plot_cumulative_turnover_usdc(artifacts),
        plot_material_reallocation_counts(artifacts),
        plot_reward_curves(artifacts),
        plot_utility_summary(artifacts),
    ]
    output_paths.extend(plot_allocation_weights(artifacts))
    return output_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evaluation-dir",
        default=str(DEFAULT_EVALUATION_DIR),
        help="Directory containing evaluation_summary.json and the trajectories/ folder.",
    )
    parser.add_argument(
        "--summary-path",
        default="",
        help="Optional explicit evaluation_summary.json path.",
    )
    parser.add_argument(
        "--trajectory-dir",
        default="",
        help="Optional explicit directory containing trajectory_<policy>.csv files.",
    )
    parser.add_argument(
        "--output-dir",
        default="",
        help="Where to write plot PNGs. Defaults to <evaluation-dir>/plots.",
    )
    parser.add_argument(
        "--policies",
        default="",
        help=(
            "Optional comma-separated policy filter. Defaults to the canonical "
            "report-facing policy set when present."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = load_evaluation_artifacts(
        evaluation_dir=Path(args.evaluation_dir),
        summary_path=Path(args.summary_path) if args.summary_path else None,
        trajectory_dir=Path(args.trajectory_dir) if args.trajectory_dir else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
        policy_filter=parse_policy_filter(args.policies),
    )
    output_paths = generate_plots(artifacts)
    print("Generated evaluation plot files:")
    for output_path in output_paths:
        print(f"- {output_path}")


if __name__ == "__main__":
    main()
