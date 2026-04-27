from __future__ import annotations

"""Backtesting helpers built on the same MarketDrivenVaultSimulator used for training."""

import csv
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Callable, Mapping, Sequence

from .dataset import (
    load_gas_price_series_from_market_dataset,
    load_market_dataset_from_json,
    load_transition_records,
)
from .ml_dataset import chronological_split_transitions
from .simulator import MarketDrivenVaultSimulator, load_market_timeline
from .types import (
    BIPS_DENOMINATOR,
    GasModelConfig,
    DEFAULT_INITIAL_TOTAL_ASSETS,
    HOURS_PER_YEAR,
    IDLE_KEY,
    KNOWN_MARKET_IDS,
    RewardConfig,
    SimulatorState,
)

PolicyFn = Callable[[SimulatorState], Mapping[str, int]]


@dataclass(frozen=True)
class BacktestArtifacts:
    policy_name: str
    metrics: dict[str, Any]
    trajectory: list[dict[str, Any]]


EVALUATION_SUMMARY_FIELDNAMES = [
    "policy_name",
    "num_steps",
    "initial_total_assets",
    "final_total_assets",
    "cumulative_return",
    "annualized_return",
    "mean_hourly_reward",
    "total_turnover_assets",
    "total_turnover_bips",
    "number_of_reallocations",
    "material_reallocation_steps",
    "target_change_steps",
    "zero_turnover_rebalance_steps",
    "number_of_liquidity_constrained_steps",
    "total_constrained_deallocation_assets",
    "total_gas_cost",
    "max_drawdown",
    "sharpe_like_ratio",
]


def create_simulator_from_dataset(
    dataset_path: str | Path,
    *,
    market_ids: Sequence[str] | None = None,
    initial_total_assets: Decimal | int | float | str = DEFAULT_INITIAL_TOTAL_ASSETS,
    reward_config: RewardConfig | None = None,
) -> MarketDrivenVaultSimulator:
    return MarketDrivenVaultSimulator.from_json_dataset(
        dataset_path,
        market_ids=market_ids or KNOWN_MARKET_IDS,
        initial_total_assets=initial_total_assets,
        reward_config=reward_config,
    )


def build_test_window_simulator(
    dataset_path: str | Path,
    transitions_path: str | Path,
    *,
    market_ids: Sequence[str] | None = None,
    initial_total_assets: Decimal | int | float | str = DEFAULT_INITIAL_TOTAL_ASSETS,
    reward_config: RewardConfig | None = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[MarketDrivenVaultSimulator, dict[str, Any]]:
    timeline = load_market_timeline(dataset_path, market_ids=market_ids or KNOWN_MARKET_IDS)
    payload = load_transition_records(transitions_path)
    _, _, test_transitions = chronological_split_transitions(
        payload,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    if not test_transitions:
        raise ValueError("test split is empty")

    start_timestamp = int(test_transitions[0]["timestamp"])
    end_timestamp = int(test_transitions[-1]["next_timestamp"])
    window_timeline = [
        timestep
        for timestep in timeline
        if start_timestamp <= timestep.timestamp <= end_timestamp
    ]
    if len(window_timeline) < 2:
        raise ValueError("test window must contain at least two timesteps")

    gas_price_by_timestamp = load_gas_price_series_from_market_dataset(dataset_path)
    simulator = MarketDrivenVaultSimulator(
        timeline=window_timeline,
        market_ids=market_ids or KNOWN_MARKET_IDS,
        initial_total_assets=initial_total_assets,
        gas_model=(
            GasModelConfig(gas_price_by_timestamp=gas_price_by_timestamp)
            if gas_price_by_timestamp
            else None
        ),
        reward_config=reward_config,
    )
    metadata = {
        "source_dataset": str(Path(dataset_path)),
        "source_transitions": str(Path(transitions_path)),
        "simulator_core": simulator.__class__.__name__,
        "window": {
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "num_timesteps": len(window_timeline),
            "num_transitions": len(test_transitions),
        },
    }
    return simulator, metadata


def _compute_max_drawdown(total_assets_path: Sequence[float]) -> float:
    if not total_assets_path:
        return 0.0

    peak = total_assets_path[0]
    max_drawdown = 0.0
    for value in total_assets_path:
        peak = max(peak, value)
        if peak > 0:
            max_drawdown = max(max_drawdown, (peak - value) / peak)
    return max_drawdown


def _compute_annualized_return(
    *,
    initial_total_assets: float,
    final_total_assets: float,
    start_timestamp: int,
    end_timestamp: int,
) -> float:
    if initial_total_assets <= 0 or final_total_assets <= 0:
        return 0.0

    elapsed_hours = max((end_timestamp - start_timestamp) / 3600.0, 0.0)
    if elapsed_hours <= 0:
        return 0.0

    return (final_total_assets / initial_total_assets) ** (HOURS_PER_YEAR / elapsed_hours) - 1.0


def _compute_drawdown(*, value: float, peak: float) -> float:
    if peak <= 0:
        return 0.0
    return max((peak - value) / peak, 0.0)


def _trajectory_row(
    *,
    step_index: int,
    state: SimulatorState,
    reward: float,
    cumulative_reward: float,
    running_peak_total_assets: float,
    info: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    resolved_info = dict(info or {})
    reward_breakdown = resolved_info.get("reward_breakdown", {})
    if not isinstance(reward_breakdown, Mapping):
        reward_breakdown = {}

    row: dict[str, Any] = {
        "step_index": step_index,
        "timestamp": state.timestamp,
        "total_assets": float(state.total_assets),
        "idle_assets": float(state.idle_assets),
        "idle_weight_bips": state.idle_weight_bips,
        "idle_weight": state.idle_weight_bips / BIPS_DENOMINATOR,
        "reward": reward,
        "cumulative_reward": cumulative_reward,
        "drawdown": _compute_drawdown(
            value=float(state.total_assets),
            peak=running_peak_total_assets,
        ),
        "turnover_assets": float(resolved_info.get("turnover_assets", 0.0)),
        "turnover_bips": int(resolved_info.get("turnover_bips", 0)),
        "candidate_turnover_assets": float(
            resolved_info.get("candidate_turnover_assets", resolved_info.get("turnover_assets", 0.0))
        ),
        "candidate_turnover_bips": int(
            resolved_info.get("candidate_turnover_bips", resolved_info.get("turnover_bips", 0))
        ),
        "desired_deallocation_assets": float(
            resolved_info.get("desired_deallocation_assets", 0.0)
        ),
        "executed_deallocation_assets": float(
            resolved_info.get("executed_deallocation_assets", 0.0)
        ),
        "constrained_deallocation_assets": float(
            resolved_info.get("constrained_deallocation_assets", 0.0)
        ),
        "available_liquidity_assets": float(
            resolved_info.get("available_liquidity_assets", 0.0)
        ),
        "gas_cost": float(resolved_info.get("gas_cost", 0.0)),
        "turnover_penalty": float(resolved_info.get("turnover_penalty", 0.0)),
        "transaction_cost": float(resolved_info.get("transaction_cost", 0.0)),
        "earned_yield": float(resolved_info.get("earned_yield", 0.0)),
        "portfolio_instantaneous_yield_proxy": float(
            resolved_info.get("portfolio_instantaneous_yield_proxy", 0.0)
        ),
        "rolling_volatility": float(resolved_info.get("rolling_volatility", 0.0)),
        "volatility_penalty": float(resolved_info.get("volatility_penalty", 0.0)),
        "reallocated": bool(resolved_info.get("material_reallocation", False)),
        "target_changed": bool(resolved_info.get("target_changed", False)),
        "material_reallocation": bool(resolved_info.get("material_reallocation", False)),
        "noop": bool(resolved_info.get("noop", True)),
        "reward_breakdown_reward": float(reward_breakdown.get("reward", reward)),
        "reward_breakdown_earned_yield": float(reward_breakdown.get("earned_yield", 0.0)),
        "reward_breakdown_gas_cost": float(reward_breakdown.get("gas_cost", 0.0)),
        "reward_breakdown_turnover_penalty": float(
            reward_breakdown.get("turnover_penalty", 0.0)
        ),
        "reward_breakdown_volatility_penalty": float(
            reward_breakdown.get("volatility_penalty", 0.0)
        ),
    }

    target_weights = resolved_info.get("target_weights_bips", {})
    if not isinstance(target_weights, Mapping):
        target_weights = {}
    desired_deallocations = resolved_info.get("per_market_desired_deallocations", {})
    if not isinstance(desired_deallocations, Mapping):
        desired_deallocations = {}
    executed_deallocations = resolved_info.get("per_market_executed_deallocations", {})
    if not isinstance(executed_deallocations, Mapping):
        executed_deallocations = {}
    constrained_deallocations = resolved_info.get("per_market_constrained_deallocations", {})
    if not isinstance(constrained_deallocations, Mapping):
        constrained_deallocations = {}
    available_liquidity = resolved_info.get("per_market_available_liquidity", {})
    if not isinstance(available_liquidity, Mapping):
        available_liquidity = {}

    for market_id in state.market_features:
        row[f"{market_id}_assets"] = float(state.per_market_current_assets[market_id])
        row[f"{market_id}_weight_bips"] = state.per_market_current_weights_bips[market_id]
        row[f"{market_id}_weight"] = (
            state.per_market_current_weights_bips[market_id] / BIPS_DENOMINATOR
        )
        row[f"{market_id}_target_weight_bips"] = int(target_weights.get(market_id, 0))
        row[f"{market_id}_supply_apy_bips"] = state.market_features[market_id].supply_apy_bips
        row[f"{market_id}_utilization_bips"] = state.market_features[market_id].utilization_bips
        row[f"{market_id}_desired_deallocation_assets"] = float(
            desired_deallocations.get(market_id, 0.0)
        )
        row[f"{market_id}_executed_deallocation_assets"] = float(
            executed_deallocations.get(market_id, 0.0)
        )
        row[f"{market_id}_constrained_deallocation_assets"] = float(
            constrained_deallocations.get(market_id, 0.0)
        )
        row[f"{market_id}_available_liquidity_assets"] = float(
            available_liquidity.get(market_id, 0.0)
        )

    row[f"{IDLE_KEY}_target_weight_bips"] = int(target_weights.get(IDLE_KEY, state.idle_weight_bips))
    return row


def run_backtest(
    simulator: MarketDrivenVaultSimulator,
    policy_fn: PolicyFn,
    *,
    policy_name: str,
    initial_total_assets: Decimal | int | float | str | None = None,
    initial_weights_bips: Mapping[str, int] | None = None,
) -> BacktestArtifacts:
    initial_state = simulator.reset(
        initial_total_assets=initial_total_assets,
        initial_weights_bips=initial_weights_bips,
    )
    initial_total_assets_decimal = initial_state.total_assets

    rewards: list[float] = []
    cumulative_reward = 0.0
    running_peak_total_assets = float(initial_state.total_assets)
    trajectory = [
        _trajectory_row(
            step_index=0,
            state=initial_state,
            reward=0.0,
            cumulative_reward=cumulative_reward,
            running_peak_total_assets=running_peak_total_assets,
        )
    ]
    total_turnover_assets = 0.0
    total_turnover_bips = 0
    total_gas_cost = 0.0
    material_reallocation_steps = 0
    target_change_steps = 0
    zero_turnover_rebalance_steps = 0
    number_of_liquidity_constrained_steps = 0
    total_constrained_deallocation_assets = 0.0

    while not simulator.is_done:
        state = simulator.state
        action = dict(policy_fn(state))
        next_state, reward, _, info = simulator.step(action)
        reward_float = float(reward)
        rewards.append(reward_float)
        cumulative_reward += reward_float
        running_peak_total_assets = max(
            running_peak_total_assets,
            float(next_state.total_assets),
        )
        total_turnover_assets += float(info["turnover_assets"])
        total_turnover_bips += int(info["turnover_bips"])
        total_gas_cost += float(info["gas_cost"])
        target_changed = bool(info.get("target_changed", not info["noop"]))
        material_reallocation = bool(info.get("material_reallocation", not info["noop"]))
        target_change_steps += 1 if target_changed else 0
        material_reallocation_steps += 1 if material_reallocation else 0
        zero_turnover_rebalance_steps += 1 if target_changed and not material_reallocation else 0
        constrained_deallocation_assets = float(
            info.get("constrained_deallocation_assets", 0.0)
        )
        if constrained_deallocation_assets > 0:
            number_of_liquidity_constrained_steps += 1
            total_constrained_deallocation_assets += constrained_deallocation_assets

        trajectory.append(
            _trajectory_row(
                step_index=len(rewards),
                state=next_state,
                reward=reward_float,
                cumulative_reward=cumulative_reward,
                running_peak_total_assets=running_peak_total_assets,
                info=info,
            )
        )

    final_total_assets = float(simulator.state.total_assets)
    total_assets_path = [float(row["total_assets"]) for row in trajectory]
    start_timestamp = int(trajectory[0]["timestamp"])
    end_timestamp = int(trajectory[-1]["timestamp"])
    initial_total_assets_float = float(initial_total_assets_decimal)
    reward_std = pstdev(rewards) if len(rewards) > 1 else 0.0
    sharpe_like_ratio = 0.0
    if reward_std > 0:
        sharpe_like_ratio = mean(rewards) / reward_std

    metrics = {
        "policy_name": policy_name,
        "simulator_core": simulator.__class__.__name__,
        "num_steps": len(rewards),
        "initial_total_assets": initial_total_assets_float,
        "final_total_assets": final_total_assets,
        "cumulative_return": (
            final_total_assets / initial_total_assets_float - 1.0
            if initial_total_assets_decimal > 0
            else 0.0
        ),
        "annualized_return": _compute_annualized_return(
            initial_total_assets=initial_total_assets_float,
            final_total_assets=final_total_assets,
            start_timestamp=start_timestamp,
            end_timestamp=end_timestamp,
        ),
        "mean_hourly_reward": mean(rewards) if rewards else 0.0,
        "total_turnover_assets": total_turnover_assets,
        "total_turnover_bips": total_turnover_bips,
        "number_of_reallocations": material_reallocation_steps,
        "material_reallocation_steps": material_reallocation_steps,
        "target_change_steps": target_change_steps,
        "zero_turnover_rebalance_steps": zero_turnover_rebalance_steps,
        "number_of_liquidity_constrained_steps": number_of_liquidity_constrained_steps,
        "total_constrained_deallocation_assets": total_constrained_deallocation_assets,
        "total_gas_cost": total_gas_cost,
        "max_drawdown": _compute_max_drawdown(total_assets_path),
        "sharpe_like_ratio": sharpe_like_ratio,
    }
    return BacktestArtifacts(
        policy_name=policy_name,
        metrics=metrics,
        trajectory=trajectory,
    )


def compare_policies(
    simulator_factory: Callable[[], MarketDrivenVaultSimulator],
    policies: Mapping[str, PolicyFn],
    *,
    initial_total_assets: Decimal | int | float | str = DEFAULT_INITIAL_TOTAL_ASSETS,
    initial_weights_bips: Mapping[str, int] | None = None,
) -> dict[str, BacktestArtifacts]:
    results: dict[str, BacktestArtifacts] = {}
    try:
        for policy_name, policy_fn in policies.items():
            results[policy_name] = run_backtest(
                simulator_factory(),
                policy_fn,
                policy_name=policy_name,
                initial_total_assets=initial_total_assets,
                initial_weights_bips=initial_weights_bips,
            )
    finally:
        _close_policy_resources(policies)
    return results


def _close_policy_resources(policies: Mapping[str, PolicyFn]) -> None:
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


def write_evaluation_summary(
    output_path: str | Path,
    *,
    metadata: Mapping[str, Any],
    results: Mapping[str, BacktestArtifacts],
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": dict(metadata),
        "policies": {name: artifact.metrics for name, artifact in results.items()},
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_evaluation_summary_csv(
    output_path: str | Path,
    *,
    results: Mapping[str, BacktestArtifacts],
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EVALUATION_SUMMARY_FIELDNAMES)
        writer.writeheader()
        for policy_name, artifact in results.items():
            row = {"policy_name": policy_name}
            for fieldname in EVALUATION_SUMMARY_FIELDNAMES:
                if fieldname == "policy_name":
                    continue
                row[fieldname] = artifact.metrics[fieldname]
            writer.writerow(row)


def write_trajectory_csv(output_path: str | Path, artifact: BacktestArtifacts) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not artifact.trajectory:
        return

    fieldnames = list(artifact.trajectory[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(artifact.trajectory)


def trajectory_filename_for_policy(policy_name: str) -> str:
    safe_name = "".join(
        character if character.isalnum() or character == "_" else "_"
        for character in policy_name
    ).strip("_")
    if not safe_name:
        raise ValueError("policy_name must contain at least one filename-safe character")
    return f"trajectory_{safe_name}.csv"


def write_policy_trajectory_csvs(
    output_dir: str | Path,
    *,
    results: Mapping[str, BacktestArtifacts],
) -> dict[str, str]:
    resolved_output_dir = Path(output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for policy_name, artifact in results.items():
        path = resolved_output_dir / trajectory_filename_for_policy(policy_name)
        write_trajectory_csv(path, artifact)
        paths[policy_name] = str(path)
    return paths


def describe_market_dataset(dataset_path: str | Path) -> dict[str, Any]:
    dataset = load_market_dataset_from_json(dataset_path)
    return {
        "chain_id": dataset.chain_id,
        "window": {
            "start_timestamp": dataset.window.start_timestamp,
            "end_timestamp": dataset.window.end_timestamp,
            "interval": dataset.window.interval,
        },
    }
