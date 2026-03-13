import json

from baselines import rule_based_policy, static_allocation_policy
from transitions import build_transitions


def load_mock_snapshots() -> list[dict]:
    with open("../data/raw/mock_snapshots.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    snapshots = load_mock_snapshots()

    static_transitions = build_transitions(snapshots, policy_fn=static_allocation_policy)
    rule_transitions = build_transitions(snapshots, policy_fn=rule_based_policy)

    print("Static transitions:", len(static_transitions))
    if static_transitions:
        print("Static state dim:", len(static_transitions[0]["state"]))
        print("Static action dim:", len(static_transitions[0]["action"]))
        print("Static first reward:", static_transitions[0]["reward"])

    print()

    print("Rule-based transitions:", len(rule_transitions))
    if rule_transitions:
        print("Rule state dim:", len(rule_transitions[0]["state"]))
        print("Rule action dim:", len(rule_transitions[0]["action"]))
        print("Rule first reward:", rule_transitions[0]["reward"])


if __name__ == "__main__":
    main()