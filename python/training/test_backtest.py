import json

from baselines import rule_based_policy, static_allocation_policy
from backtest import run_backtest


def load_mock_snapshots() -> list[dict]:
    with open("../data/raw/mock_snapshots.json", "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    snapshots = load_mock_snapshots()

    static_results = run_backtest(
        snapshots=snapshots,
        policy_fn=static_allocation_policy,
        policy_name="static_allocation",
    )

    rule_results = run_backtest(
        snapshots=snapshots,
        policy_fn=rule_based_policy,
        policy_name="rule_based",
    )

    print("=== Static Allocation ===")
    print(f"Steps: {static_results['num_steps']}")
    print(f"Average reward: {static_results['average_reward']:.6f}")
    print(f"Average idle weight: {static_results['average_idle_weight_bips']:.2f}")
    print(f"Average weighted utilization: {static_results['average_weighted_utilization_bips']:.2f}")
    print(f"Average turnover: {static_results['average_turnover_bips']:.2f}")
    print()

    print("=== Rule-Based Allocation ===")
    print(f"Steps: {rule_results['num_steps']}")
    print(f"Average reward: {rule_results['average_reward']:.6f}")
    print(f"Average idle weight: {rule_results['average_idle_weight_bips']:.2f}")
    print(f"Average weighted utilization: {rule_results['average_weighted_utilization_bips']:.2f}")
    print(f"Average turnover: {rule_results['average_turnover_bips']:.2f}")


if __name__ == "__main__":
    main()