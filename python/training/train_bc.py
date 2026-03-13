from __future__ import annotations

import json

import torch
import torch.nn as nn
import torch.optim as optim

from baselines import rule_based_policy
from ml_dataset import build_transition_dataset
from transitions import build_transitions


class BCPolicyNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def load_mock_snapshots() -> list[dict]:
    with open("../data/raw/mock_snapshots.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    snapshots = load_mock_snapshots()
    transitions = build_transitions(snapshots, policy_fn=rule_based_policy)
    dataset = build_transition_dataset(transitions)

    x = torch.tensor(dataset.states, dtype=torch.float32)
    y = torch.tensor(dataset.actions, dtype=torch.float32)

    state_dim = x.shape[1]
    action_dim = y.shape[1]

    model = BCPolicyNetwork(state_dim, action_dim)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    epochs = 200

    for epoch in range(epochs):
        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.6f}")

    with torch.no_grad():
        pred = model(x)

    print("\nTarget actions:")
    print(y)

    print("\nPredicted actions:")
    print(pred)

    torch.save(model.state_dict(), "../data/processed/bc_policy.pt")
    print("\nSaved model to ../data/processed/bc_policy.pt")


if __name__ == "__main__":
    main()