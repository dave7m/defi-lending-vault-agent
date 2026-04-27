from __future__ import annotations

import os
import sys
from pathlib import Path

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
PACKAGE_ROOT_PATH = Path(PACKAGE_ROOT)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

import torch

try:
    from .dataset import load_transition_records, save_transition_records
    from .ml_dataset import build_transition_dataset_splits
    from .simulator import MarketDrivenVaultSimulator
    from .td3bc import TD3BCAgent
    from .transitions import (
        generate_transition_rollout,
        make_yield_chasing_policy,
        resolve_initial_weights,
    )
    from .types import DEFAULT_INITIAL_TOTAL_ASSETS, KNOWN_MARKET_IDS
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.dataset import load_transition_records, save_transition_records
    from training.ml_dataset import build_transition_dataset_splits
    from training.simulator import MarketDrivenVaultSimulator
    from training.td3bc import TD3BCAgent
    from training.transitions import (
        generate_transition_rollout,
        make_yield_chasing_policy,
        resolve_initial_weights,
    )
    from training.types import DEFAULT_INITIAL_TOTAL_ASSETS, KNOWN_MARKET_IDS


def ensure_processed_dir() -> Path:
    out_dir = PACKAGE_ROOT_PATH / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def load_or_generate_transition_payload() -> dict:
    processed_dir = ensure_processed_dir()
    transition_path = processed_dir / "morpho_market_transitions.json"

    if transition_path.exists():
        return load_transition_records(transition_path)

    raw_dataset_path = PACKAGE_ROOT_PATH / "data" / "raw" / "morpho_market_dataset.json"
    simulator = MarketDrivenVaultSimulator.from_json_dataset(
        raw_dataset_path,
        market_ids=KNOWN_MARKET_IDS,
        initial_total_assets=DEFAULT_INITIAL_TOTAL_ASSETS,
    )
    initial_weights = resolve_initial_weights(KNOWN_MARKET_IDS, setup="equal_weight")
    rollout = generate_transition_rollout(
        simulator=simulator,
        policy_fn=make_yield_chasing_policy(),
        initial_total_assets=DEFAULT_INITIAL_TOTAL_ASSETS,
        initial_weights_bips=initial_weights,
    )
    payload = {
        "source_dataset": str(raw_dataset_path),
        "behavior_policy": "yield_chasing",
        "initial_setup": "equal_weight",
        "initial_total_assets": DEFAULT_INITIAL_TOTAL_ASSETS,
        "initial_market_weights_bips": initial_weights,
        "state_feature_names": rollout.state_feature_names,
        "action_feature_names": rollout.action_feature_names,
        "diagnostics": rollout.diagnostics,
        "transitions": rollout.transitions,
    }
    save_transition_records(transition_path, payload)
    return payload


def main() -> None:
    transition_payload = load_or_generate_transition_payload()
    dataset_splits = build_transition_dataset_splits(transition_payload)

    states = torch.tensor(dataset_splits.train.states, dtype=torch.float32)
    actions = torch.tensor(dataset_splits.train.actions, dtype=torch.float32)
    rewards = torch.tensor(dataset_splits.train.rewards, dtype=torch.float32).unsqueeze(-1)
    next_states = torch.tensor(dataset_splits.train.next_states, dtype=torch.float32)
    dones = torch.tensor(dataset_splits.train.dones, dtype=torch.float32).unsqueeze(-1)

    state_dim = states.shape[1]
    action_dim = actions.shape[1]

    agent = TD3BCAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        device="cpu",
        gamma=0.99,
        tau=0.005,
        policy_noise=0.01,
        noise_clip=0.02,
        policy_delay=2,
        alpha=0.1,
    )

    epochs = 100

    for epoch in range(epochs):
        metrics = agent.train_step(
            state=states,
            action=actions,
            reward=rewards,
            next_state=next_states,
            done=dones,
        )

        if epoch % 25 == 0:
            print(
                f"Epoch {epoch:03d} | "
                f"C1 {metrics['critic1_loss']:.6f} | "
                f"C2 {metrics['critic2_loss']:.6f} | "
                f"Actor {metrics['actor_loss']:.6f} | "
                f"BC {metrics['bc_loss']:.6f}"
            )

    with torch.no_grad():
        predicted_actions = agent.act(states)

    print("\nTarget actions:")
    print(actions)

    print("\nPredicted actions:")
    print(predicted_actions)

    out_dir = ensure_processed_dir()
    save_path = out_dir / "td3bc_policy.pt"
    agent.save(str(save_path))
    print(f"\nSaved model to {save_path}")


if __name__ == "__main__":
    main()
