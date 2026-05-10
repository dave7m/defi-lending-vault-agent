from __future__ import annotations

"""Train TD3-BC from simulator-generated Morpho market transitions, then evaluate on hold-out."""

import argparse
import copy
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import torch

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
PACKAGE_ROOT_PATH = Path(PACKAGE_ROOT)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from .dataset import load_market_dataset_from_json, load_transition_records, save_transition_records
from .evaluation import evaluate_policies
from .ml_dataset import build_transition_dataset_splits
from .simulator import MarketDrivenVaultSimulator
from .td3bc import TD3BCAgent
from .transitions import (
    STATE_SCHEMA_VERSION,
    generate_transition_rollout,
    get_action_feature_names,
    get_state_feature_names,
    resolve_behavior_policy,
    resolve_initial_weights,
)
from .types import (
    DEFAULT_FLAT_REBALANCE_COST_ASSETS,
    DEFAULT_INITIAL_TOTAL_ASSETS,
    KNOWN_MARKET_IDS,
    RewardConfig,
)


def train_td3bc_from_market_data(
    *,
    dataset_path: str | Path = "python/data/raw/morpho_market_dataset.json",
    transitions_path: str | Path = "python/data/processed/morpho_market_transitions.json",
    policy_name: str = "yield_chasing",
    initial_setup: str = "equal_weight",
    custom_initial_weights_json: str = "",
    initial_total_assets: str = DEFAULT_INITIAL_TOTAL_ASSETS,
    epochs: int = 100,
    volatility_window_steps: int = 24,
    rebalance_materiality_bips: int = 10,
    batch_size: int = 64,
    eval_every: int = 1,
    save_best_only: bool = False,
    seed: int = 7,
    checkpoint_path: str | Path = "python/data/processed/td3bc_policy.pt",
    summary_output_path: str | Path = "python/data/processed/evaluation_summary.json",
    summary_csv_output_path: str | Path = "python/data/processed/evaluation_summary.csv",
    trajectory_output_path: str | Path = "python/data/processed/trajectories",
    include_ts_external_policies: bool = True,
    regenerate_incompatible_transitions: bool = False,
) -> dict[str, Any]:
    ensure_processed_dir()
    set_deterministic_seed(seed)

    transition_payload = load_or_generate_transition_payload(
        dataset_path=dataset_path,
        transitions_path=transitions_path,
        policy_name=policy_name,
        initial_setup=initial_setup,
        initial_total_assets=initial_total_assets,
        volatility_window_steps=volatility_window_steps,
        rebalance_materiality_bips=rebalance_materiality_bips,
        custom_initial_weights_json=custom_initial_weights_json,
        regenerate_incompatible_transitions=regenerate_incompatible_transitions,
    )
    dataset_splits = build_transition_dataset_splits(transition_payload)

    train_states = torch.tensor(dataset_splits.train.states, dtype=torch.float32)
    train_actions = torch.tensor(dataset_splits.train.actions, dtype=torch.float32)
    train_rewards = torch.tensor(dataset_splits.train.rewards, dtype=torch.float32).unsqueeze(-1)
    train_next_states = torch.tensor(dataset_splits.train.next_states, dtype=torch.float32)
    train_dones = torch.tensor(dataset_splits.train.dones, dtype=torch.float32).unsqueeze(-1)

    val_states = torch.tensor(dataset_splits.validation.states, dtype=torch.float32)
    val_actions = torch.tensor(dataset_splits.validation.actions, dtype=torch.float32)

    agent = TD3BCAgent(
        state_dim=train_states.shape[1],
        action_dim=train_actions.shape[1],
        device="cpu",
        gamma=0.99,
        tau=0.005,
        policy_noise=0.01,
        noise_clip=0.02,
        policy_delay=2,
        alpha=0.1,
    )

    best_validation_loss = float("inf")
    best_checkpoint: dict[str, Any] | None = None
    final_validation_loss = float("nan")
    final_training_metrics: dict[str, float] = {}

    for epoch in range(epochs):
        metrics = train_for_epoch(
            agent=agent,
            train_states=train_states,
            train_actions=train_actions,
            train_rewards=train_rewards,
            train_next_states=train_next_states,
            train_dones=train_dones,
            batch_size=batch_size,
        )
        final_training_metrics = metrics
        validation_loss = final_validation_loss
        if should_run_validation(epoch, epochs, eval_every):
            validation_loss = compute_validation_policy_loss(agent, val_states, val_actions)
            final_validation_loss = validation_loss
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_checkpoint = {
                    "actor": copy.deepcopy(agent.actor.state_dict()),
                    "critic1": copy.deepcopy(agent.critic1.state_dict()),
                    "critic2": copy.deepcopy(agent.critic2.state_dict()),
                    "actor_target": copy.deepcopy(agent.actor_target.state_dict()),
                    "critic1_target": copy.deepcopy(agent.critic1_target.state_dict()),
                    "critic2_target": copy.deepcopy(agent.critic2_target.state_dict()),
                }

        if epoch % 25 == 0 or epoch == epochs - 1:
            print(
                f"Epoch {epoch:03d} | "
                f"C1 {metrics['critic1_loss']:.6f} | "
                f"C2 {metrics['critic2_loss']:.6f} | "
                f"Actor {metrics['actor_loss']:.6f} | "
                f"BC {metrics['bc_loss']:.6f} | "
                f"ValBC {validation_loss:.6f}"
            )

    if save_best_only and best_checkpoint is not None:
        agent.load_state_dicts(best_checkpoint)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_metadata = {
        "state_dim": train_states.shape[1],
        "action_dim": train_actions.shape[1],
        "market_ids": list(KNOWN_MARKET_IDS),
        "state_schema_version": STATE_SCHEMA_VERSION,
        "state_feature_names": transition_payload.get("state_feature_names", []),
        "action_feature_names": transition_payload.get("action_feature_names", []),
        "train_state_stats": {
            "mean": dataset_splits.train.state_stats.mean,
            "std": dataset_splits.train.state_stats.std,
        },
        "seed": seed,
        "initial_total_assets": initial_total_assets,
        "volatility_window_steps": volatility_window_steps,
        "rebalance_materiality_bips": rebalance_materiality_bips,
        "flat_rebalance_cost_assets": str(DEFAULT_FLAT_REBALANCE_COST_ASSETS),
        "batch_size": batch_size,
        "eval_every": eval_every,
        "save_best_only": save_best_only,
        "best_validation_policy_loss": best_validation_loss,
        "final_validation_policy_loss": final_validation_loss,
        "final_training_metrics": final_training_metrics,
        "simulator_core": transition_payload.get("simulator_core", "MarketDrivenVaultSimulator"),
    }
    agent.save(str(checkpoint_path), metadata=checkpoint_metadata)
    print(f"Saved TD3-BC checkpoint to {checkpoint_path}")

    evaluation_results = evaluate_policies(
        dataset_path=dataset_path,
        transitions_path=transitions_path,
        checkpoint_path=checkpoint_path,
        summary_output_path=summary_output_path,
        summary_csv_output_path=summary_csv_output_path,
        trajectory_output_path=trajectory_output_path,
        initial_total_assets=initial_total_assets,
        volatility_window_steps=volatility_window_steps,
        rebalance_materiality_bips=rebalance_materiality_bips,
        include_ts_external_policies=include_ts_external_policies,
    )
    print(f"Saved evaluation summary to {summary_output_path}")
    print(f"Saved evaluation summary CSV to {summary_csv_output_path}")
    print(f"Saved per-policy evaluation trajectories to {trajectory_output_path}")

    return {
        "seed": seed,
        "checkpoint_path": str(checkpoint_path),
        "summary_output_path": str(Path(summary_output_path)),
        "summary_csv_output_path": str(Path(summary_csv_output_path)),
        "trajectory_output_path": str(Path(trajectory_output_path)),
        "transitions_path": str(Path(transitions_path)),
        "training": checkpoint_metadata,
        "evaluation_results": evaluation_results,
    }


def ensure_processed_dir() -> Path:
    out_dir = PACKAGE_ROOT_PATH / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def set_deterministic_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_or_generate_transition_payload(
    *,
    dataset_path: str | Path,
    transitions_path: str | Path,
    policy_name: str,
    initial_setup: str,
    initial_total_assets: str,
    volatility_window_steps: int = 24,
    rebalance_materiality_bips: int = 10,
    custom_initial_weights_json: str = "",
    regenerate_incompatible_transitions: bool = False,
) -> dict[str, Any]:
    transitions_path = Path(transitions_path)
    expected_state_feature_names = get_state_feature_names(list(KNOWN_MARKET_IDS))
    expected_action_feature_names = get_action_feature_names(list(KNOWN_MARKET_IDS))
    if transitions_path.exists():
        payload = load_transition_records(transitions_path)
        try:
            validate_transition_payload_compatibility(
                payload,
                expected_state_feature_names=expected_state_feature_names,
                expected_action_feature_names=expected_action_feature_names,
                expected_volatility_window_steps=volatility_window_steps,
                expected_rebalance_materiality_bips=rebalance_materiality_bips,
                expected_initial_total_assets=initial_total_assets,
                expected_flat_rebalance_cost_assets=str(DEFAULT_FLAT_REBALANCE_COST_ASSETS),
                transitions_path=transitions_path,
            )
            return payload
        except ValueError as exc:
            if not regenerate_incompatible_transitions:
                raise
            print(
                f"Regenerating incompatible transition dataset at {transitions_path}: {exc}"
            )

    dataset = load_market_dataset_from_json(dataset_path)
    custom_initial_weights = json.loads(custom_initial_weights_json) if custom_initial_weights_json else None
    initial_weights = resolve_initial_weights(
        market_ids=KNOWN_MARKET_IDS,
        setup=initial_setup,
        custom_weights_bips=custom_initial_weights,
    )
    simulator = MarketDrivenVaultSimulator.from_json_dataset(
        dataset_path,
        market_ids=KNOWN_MARKET_IDS,
        initial_total_assets=initial_total_assets,
        reward_config=RewardConfig(
            volatility_window_steps=volatility_window_steps,
            rebalance_materiality_bips=rebalance_materiality_bips,
        ),
    )
    rollout = generate_transition_rollout(
        simulator=simulator,
        policy_fn=resolve_behavior_policy(policy_name),
        initial_total_assets=initial_total_assets,
        initial_weights_bips=initial_weights,
    )
    payload = {
        "source_dataset": str(Path(dataset_path)),
        "chain_id": dataset.chain_id,
        "window": {
            "startTimestamp": dataset.window.start_timestamp,
            "endTimestamp": dataset.window.end_timestamp,
            "interval": dataset.window.interval,
        },
        "behavior_policy": policy_name,
        "initial_setup": initial_setup,
        "initial_total_assets": initial_total_assets,
        "initial_market_weights_bips": initial_weights,
        "reward_config": {
            "rebalance_materiality_bips": rebalance_materiality_bips,
        },
        "diagnostic_config": {
            "volatility_window_steps": volatility_window_steps,
        },
        "gas_model": {
            "flat_rebalance_cost_assets": str(DEFAULT_FLAT_REBALANCE_COST_ASSETS),
        },
        "state_schema_version": STATE_SCHEMA_VERSION,
        "state_feature_names": rollout.state_feature_names,
        "action_feature_names": rollout.action_feature_names,
        "diagnostics": rollout.diagnostics,
        "simulator_core": simulator.__class__.__name__,
        "transitions": rollout.transitions,
    }
    save_transition_records(transitions_path, payload)
    return payload


def compute_validation_policy_loss(agent: TD3BCAgent, states: torch.Tensor, actions: torch.Tensor) -> float:
    with torch.no_grad():
        predicted_actions = agent.act(states)
        return float(torch.mean((predicted_actions - actions) ** 2).item())


def validate_transition_payload_compatibility(
    payload: dict[str, Any],
    *,
    expected_state_feature_names: list[str],
    expected_action_feature_names: list[str],
    expected_volatility_window_steps: int,
    expected_rebalance_materiality_bips: int,
    expected_initial_total_assets: str,
    expected_flat_rebalance_cost_assets: str,
    transitions_path: str | Path,
) -> None:
    actual_state_feature_names = [str(name) for name in payload.get("state_feature_names", [])]
    actual_action_feature_names = [str(name) for name in payload.get("action_feature_names", [])]
    actual_schema_version = payload.get("state_schema_version")
    actual_reward_config = payload.get("reward_config", {})
    actual_diagnostic_config = payload.get("diagnostic_config", {})
    actual_gas_model = payload.get("gas_model", {})

    if actual_schema_version != STATE_SCHEMA_VERSION:
        raise ValueError(
            f"Transition dataset {transitions_path} is incompatible with the current state schema: "
            f"expected state_schema_version={STATE_SCHEMA_VERSION}, got {actual_schema_version!r}. "
            "Regenerate transitions with the current training pipeline."
        )
    if actual_state_feature_names != expected_state_feature_names:
        raise ValueError(
            f"Transition dataset {transitions_path} has incompatible state_feature_names. "
            "Regenerate transitions with the current training pipeline."
        )
    if actual_action_feature_names != expected_action_feature_names:
        raise ValueError(
            f"Transition dataset {transitions_path} has incompatible action_feature_names. "
            "Regenerate transitions with the current training pipeline."
        )
    if "volatility_penalty_rate" in actual_reward_config:
        raise ValueError(
            f"Transition dataset {transitions_path} contains removed volatility_penalty_rate "
            "reward configuration. Regenerate transitions with the current reward pipeline."
        )
    if "volatility_window_steps" in actual_reward_config:
        raise ValueError(
            f"Transition dataset {transitions_path} stores volatility_window_steps in "
            "reward_config. Regenerate transitions with the current diagnostic schema."
        )
    if not isinstance(actual_diagnostic_config, dict):
        actual_diagnostic_config = {}
    actual_volatility_window_steps = int(
        actual_diagnostic_config.get("volatility_window_steps", 24)
    )
    if actual_volatility_window_steps != int(expected_volatility_window_steps):
        raise ValueError(
            f"Transition dataset {transitions_path} was generated with volatility_window_steps="
            f"{actual_volatility_window_steps}, expected {expected_volatility_window_steps}. "
            "Regenerate transitions with the current training pipeline."
        )
    actual_rebalance_materiality_bips = int(actual_reward_config.get("rebalance_materiality_bips", -1))
    if actual_rebalance_materiality_bips != int(expected_rebalance_materiality_bips):
        raise ValueError(
            f"Transition dataset {transitions_path} was generated with rebalance_materiality_bips="
            f"{actual_rebalance_materiality_bips}, expected {expected_rebalance_materiality_bips}. "
            "Regenerate transitions with the current training pipeline."
        )
    actual_initial_total_assets = str(payload.get("initial_total_assets", ""))
    if actual_initial_total_assets != str(expected_initial_total_assets):
        raise ValueError(
            f"Transition dataset {transitions_path} was generated with initial_total_assets="
            f"{actual_initial_total_assets}, expected {expected_initial_total_assets}. "
            "Regenerate transitions with the current raw-unit training pipeline."
        )
    if not isinstance(actual_gas_model, dict):
        actual_gas_model = {}
    actual_flat_rebalance_cost_assets = str(
        actual_gas_model.get("flat_rebalance_cost_assets", "")
    )
    if actual_flat_rebalance_cost_assets != str(expected_flat_rebalance_cost_assets):
        raise ValueError(
            f"Transition dataset {transitions_path} was generated with flat_rebalance_cost_assets="
            f"{actual_flat_rebalance_cost_assets or '<missing>'}, expected "
            f"{expected_flat_rebalance_cost_assets}. Regenerate transitions with the "
            "current flat transaction-cost model."
        )


def iterate_minibatch_indices(
    dataset_size: int,
    batch_size: int,
) -> list[torch.Tensor]:
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    shuffled_indices = torch.randperm(dataset_size)
    return [
        shuffled_indices[start : min(start + batch_size, dataset_size)]
        for start in range(0, dataset_size, batch_size)
    ]


def should_run_validation(epoch_index: int, num_epochs: int, eval_every: int) -> bool:
    if eval_every <= 0:
        raise ValueError("eval_every must be positive")
    return epoch_index % eval_every == 0 or epoch_index == num_epochs - 1


def train_for_epoch(
    *,
    agent: TD3BCAgent,
    train_states: torch.Tensor,
    train_actions: torch.Tensor,
    train_rewards: torch.Tensor,
    train_next_states: torch.Tensor,
    train_dones: torch.Tensor,
    batch_size: int,
) -> dict[str, float]:
    batch_metrics: list[dict[str, float]] = []
    for batch_indices in iterate_minibatch_indices(len(train_states), batch_size):
        batch_metrics.append(
            agent.train_step(
                state=train_states[batch_indices],
                action=train_actions[batch_indices],
                reward=train_rewards[batch_indices],
                next_state=train_next_states[batch_indices],
                done=train_dones[batch_indices],
            )
        )

    averaged_metrics: dict[str, float] = {}
    for metric_name in batch_metrics[0]:
        finite_values = [
            float(metrics[metric_name])
            for metrics in batch_metrics
            if metrics[metric_name] == metrics[metric_name]
        ]
        averaged_metrics[metric_name] = (
            sum(finite_values) / len(finite_values) if finite_values else float("nan")
        )
    return averaged_metrics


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
        help="Where to read or write the simulator-generated transition dataset JSON.",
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
    parser.add_argument("--epochs", type=int, default=100, help="Number of TD3-BC training epochs.")
    parser.add_argument(
        "--volatility-window-steps",
        type=int,
        default=24,
        help="Episode-local rolling window length used for volatility diagnostics.",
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
        "--batch-size",
        type=int,
        default=64,
        help="Minibatch size for offline TD3-BC updates.",
    )
    parser.add_argument(
        "--eval-every",
        type=int,
        default=1,
        help="Evaluate validation imitation loss every N epochs and always on the final epoch.",
    )
    parser.add_argument(
        "--save-best-only",
        action="store_true",
        help="Persist only the best-validation checkpoint instead of the final training state.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Deterministic seed.")
    parser.add_argument(
        "--checkpoint-path",
        default="python/data/processed/td3bc_policy.pt",
        help="Where to write the trained TD3-BC checkpoint.",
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
            "Directory for per-policy held-out trajectory CSVs. If a .csv path is provided, "
            "per-policy files are written to its parent and the TD3-BC legacy CSV is also written there."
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
    result = train_td3bc_from_market_data(
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path,
        policy_name=args.policy,
        initial_setup=args.initial_setup,
        custom_initial_weights_json=args.custom_initial_weights_json,
        initial_total_assets=args.initial_total_assets,
        epochs=args.epochs,
        volatility_window_steps=args.volatility_window_steps,
        rebalance_materiality_bips=args.rebalance_materiality_bips,
        batch_size=args.batch_size,
        eval_every=args.eval_every,
        save_best_only=args.save_best_only,
        seed=args.seed,
        checkpoint_path=args.checkpoint_path,
        summary_output_path=args.summary_output,
        summary_csv_output_path=args.summary_csv_output,
        trajectory_output_path=args.trajectory_output,
        include_ts_external_policies=args.include_ts_external_policies,
    )
    for name, artifact in result["evaluation_results"].items():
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
