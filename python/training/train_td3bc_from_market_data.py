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
    generate_transition_rollout,
    resolve_behavior_policy,
    resolve_initial_weights,
)
from .types import KNOWN_MARKET_IDS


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
    custom_initial_weights_json: str = "",
) -> dict[str, Any]:
    transitions_path = Path(transitions_path)
    if transitions_path.exists():
        return load_transition_records(transitions_path)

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
        default="1000000",
        help="Initial simulated vault asset balance.",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Number of TD3-BC training epochs.")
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
        "--trajectory-output",
        default="python/data/processed/test_trajectory.csv",
        help="Where to write the TD3-BC held-out trajectory CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_processed_dir()
    set_deterministic_seed(args.seed)

    transition_payload = load_or_generate_transition_payload(
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path,
        policy_name=args.policy,
        initial_setup=args.initial_setup,
        initial_total_assets=args.initial_total_assets,
        custom_initial_weights_json=args.custom_initial_weights_json,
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

    for epoch in range(args.epochs):
        metrics = agent.train_step(
            state=train_states,
            action=train_actions,
            reward=train_rewards,
            next_state=train_next_states,
            done=train_dones,
        )
        validation_loss = compute_validation_policy_loss(agent, val_states, val_actions)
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

        if epoch % 25 == 0 or epoch == args.epochs - 1:
            print(
                f"Epoch {epoch:03d} | "
                f"C1 {metrics['critic1_loss']:.6f} | "
                f"C2 {metrics['critic2_loss']:.6f} | "
                f"Actor {metrics['actor_loss']:.6f} | "
                f"BC {metrics['bc_loss']:.6f} | "
                f"ValBC {validation_loss:.6f}"
            )

    if best_checkpoint is not None:
        agent.load_state_dicts(best_checkpoint)

    checkpoint_path = Path(args.checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(
        str(checkpoint_path),
        metadata={
            "state_dim": train_states.shape[1],
            "action_dim": train_actions.shape[1],
            "market_ids": list(KNOWN_MARKET_IDS),
            "state_feature_names": transition_payload.get("state_feature_names", []),
            "action_feature_names": transition_payload.get("action_feature_names", []),
            "train_state_stats": {
                "mean": dataset_splits.train.state_stats.mean,
                "std": dataset_splits.train.state_stats.std,
            },
            "seed": args.seed,
            "best_validation_policy_loss": best_validation_loss,
            "simulator_core": transition_payload.get("simulator_core", "MarketDrivenVaultSimulator"),
        },
    )
    print(f"Saved TD3-BC checkpoint to {checkpoint_path}")

    evaluate_policies(
        dataset_path=args.dataset_path,
        transitions_path=args.transitions_path,
        checkpoint_path=checkpoint_path,
        summary_output_path=args.summary_output,
        trajectory_output_path=args.trajectory_output,
        initial_total_assets=args.initial_total_assets,
    )
    print(f"Saved evaluation summary to {args.summary_output}")
    print(f"Saved TD3-BC test trajectory to {args.trajectory_output}")


if __name__ == "__main__":
    main()
