from __future__ import annotations

import json
from pathlib import Path

import torch

from baselines import rule_based_policy
from ml_dataset import build_transition_dataset
from td3bc import TD3BCAgent
from transitions import build_transitions


def load_mock_snapshots() -> list[dict]:
    with open("../data/raw/mock_snapshots.json", "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_processed_dir() -> Path:
    out_dir = Path("../data/processed")
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def main() -> None:
    snapshots = load_mock_snapshots()
    transitions = build_transitions(snapshots, policy_fn=rule_based_policy)
    dataset = build_transition_dataset(transitions)

    states = torch.tensor(dataset.states, dtype=torch.float32)
    actions = torch.tensor(dataset.actions, dtype=torch.float32)
    rewards = torch.tensor(dataset.rewards, dtype=torch.float32).unsqueeze(-1)
    next_states = torch.tensor(dataset.next_states, dtype=torch.float32)
    dones = torch.tensor(dataset.dones, dtype=torch.float32).unsqueeze(-1)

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