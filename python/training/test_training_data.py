import json

from baselines import rule_based_policy
from ml_dataset import build_transition_dataset
from transitions import build_transitions


def load_mock_snapshots() -> list[dict]:
    with open("../data/raw/mock_snapshots.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    snapshots = load_mock_snapshots()
    transitions = build_transitions(snapshots, policy_fn=rule_based_policy)
    dataset = build_transition_dataset(transitions)

    print("Number of transitions:", len(dataset.states))
    print("State dimension:", len(dataset.states[0]))
    print("Action dimension:", len(dataset.actions[0]))
    print("First normalized state:", dataset.states[0])
    print("First action:", dataset.actions[0])
    print("First reward:", dataset.rewards[0])


if __name__ == "__main__":
    main()