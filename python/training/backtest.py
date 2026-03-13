from __future__ import annotations

from typing import Any, Callable

from reward import compute_reward

PolicyFn = Callable[[dict[str, Any]], dict[str, int]]


def run_backtest(
    snapshots: list[dict[str, Any]],
    policy_fn: PolicyFn,
    policy_name: str,
) -> dict[str, Any]:
    if not snapshots:
        return {
            "policy_name": policy_name,
            "num_steps": 0,
            "average_reward": 0.0,
            "total_reward": 0.0,
            "average_idle_weight_bips": 0.0,
            "average_weighted_utilization_bips": 0.0,
            "average_turnover_bips": 0.0,
            "history": [],
        }

    history: list[dict[str, Any]] = []
    previous_weights: dict[str, int] | None = None

    for snapshot in snapshots:
        weights = policy_fn(snapshot)
        reward_info = compute_reward(snapshot, weights, previous_weights)

        history.append(
            {
                "timestamp": snapshot["timestamp"],
                "weights": weights,
                **reward_info,
            }
        )

        previous_weights = weights

    num_steps = len(history)
    total_reward = sum(step["reward"] for step in history)
    average_reward = total_reward / num_steps

    average_idle_weight_bips = sum(step["idle_weight_bips"] for step in history) / num_steps
    average_weighted_utilization_bips = (
        sum(step["weighted_utilization_bips"] for step in history) / num_steps
    )
    average_turnover_bips = sum(step["turnover_bips"] for step in history) / num_steps

    return {
        "policy_name": policy_name,
        "num_steps": num_steps,
        "average_reward": average_reward,
        "total_reward": total_reward,
        "average_idle_weight_bips": average_idle_weight_bips,
        "average_weighted_utilization_bips": average_weighted_utilization_bips,
        "average_turnover_bips": average_turnover_bips,
        "history": history,
    }