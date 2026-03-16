from __future__ import annotations

import json

import torch

from baselines import rule_based_policy
from ml_dataset import build_transition_dataset
from td3bc import TD3BCAgent
from transitions import build_transitions


def load_mock_snapshots() -> list[dict]:
    with open("../data/raw/mock_snapshots.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    snapshots = load_mock_snapshots()
    transitions = build_transitions(snapshots, policy_fn=rule_based_policy)
    dataset = build_transition_dataset(transitions)

    states = torch.tensor(dataset.states, dtype=torch.float32)
    actions = torch.tensor(dataset.actions, dtype=torch.float32)

    agent = TD3BCAgent(
        state_dim=states.shape[1],
        action_dim=actions.shape[1],
        device="cpu",
    )

    checkpoint = torch.load("../data/processed/td3bc_policy.pt", map_location="cpu")
    agent.actor.load_state_dict(checkpoint["actor"])
    agent.critic1.load_state_dict(checkpoint["critic1"])
    agent.critic2.load_state_dict(checkpoint["critic2"])
    agent.actor_target.load_state_dict(checkpoint["actor_target"])
    agent.critic1_target.load_state_dict(checkpoint["critic1_target"])
    agent.critic2_target.load_state_dict(checkpoint["critic2_target"])

    with torch.no_grad():
        pred = agent.act(states)

    print("Target actions:")
    print(actions)
    print("\nPredicted actions:")
    print(pred)
    print("\nRow sums:")
    print(pred.sum(dim=1))


if __name__ == "__main__":
    main()