from __future__ import annotations

"""
Generate offline RL transitions from Morpho hourly market data.

Example:
python python/training/generate_transitions_from_market_data.py \
  --policy yield_chasing \
  --initial-setup equal_weight \
  --output python/data/processed/morpho_market_transitions.json
"""

import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(THIS_DIR)
if sys.path and os.path.abspath(sys.path[0]) == THIS_DIR:
    sys.path.pop(0)
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from .dataset import load_market_dataset_from_json, save_transition_records
from .simulator import MarketDrivenVaultSimulator
from .transitions import (
    STATE_SCHEMA_VERSION,
    generate_transition_rollout,
    resolve_behavior_policy,
    resolve_initial_weights,
)
from .types import DEFAULT_INITIAL_TOTAL_ASSETS, KNOWN_MARKET_IDS, RewardConfig



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-path",
        default="python/data/raw/morpho_market_dataset.json",
        help="Path to the historical Morpho market dataset JSON.",
    )
    parser.add_argument(
        "--output",
        default="python/data/processed/morpho_market_transitions.json",
        help="Where to write the generated transition dataset JSON.",
    )
    parser.add_argument(
        "--policy",
        choices=("equal_weight", "yield_chasing", "no_op"),
        default="yield_chasing",
        help="Behavior policy used to generate rollout actions.",
    )
    parser.add_argument(
        "--initial-setup",
        choices=("equal_weight", "all_idle", "custom"),
        default="all_idle",
        help="Initial portfolio setup before the first simulated step.",
    )
    parser.add_argument(
        "--initial-total-assets",
        default=DEFAULT_INITIAL_TOTAL_ASSETS,
        help="Initial simulated vault asset balance in raw asset base units.",
    )
    parser.add_argument(
        "--volatility-penalty-rate",
        default="0",
        help="Decimal coefficient for simulator volatility penalty: lambda_vol * sigma_t.",
    )
    parser.add_argument(
        "--volatility-window-steps",
        type=int,
        default=24,
        help="Episode-local rolling window length used to compute volatility sigma_t.",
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
        "--custom-initial-weights-json",
        default="",
        help="JSON object of market->weight_bips used when --initial-setup custom.",
    )
    return parser.parse_args()


def load_custom_weights(raw_json: str) -> dict[str, int] | None:
    if not raw_json:
        return None

    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("custom initial weights must decode to an object")

    return {str(market_id).lower(): int(weight) for market_id, weight in parsed.items()}


def main() -> None:
    args = parse_args()

    dataset = load_market_dataset_from_json(args.dataset_path)
    custom_initial_weights = load_custom_weights(args.custom_initial_weights_json)
    initial_weights = resolve_initial_weights(
        market_ids=KNOWN_MARKET_IDS,
        setup=args.initial_setup,
        custom_weights_bips=custom_initial_weights,
    )
    policy_fn = resolve_behavior_policy(args.policy)

    simulator = MarketDrivenVaultSimulator.from_json_dataset(
        args.dataset_path,
        market_ids=KNOWN_MARKET_IDS,
        initial_total_assets=args.initial_total_assets,
        reward_config=RewardConfig(
            volatility_penalty_rate=Decimal(args.volatility_penalty_rate),
            volatility_window_steps=args.volatility_window_steps,
            rebalance_materiality_bips=args.rebalance_materiality_bips,
        ),
    )
    rollout = generate_transition_rollout(
        simulator=simulator,
        policy_fn=policy_fn,
        initial_total_assets=args.initial_total_assets,
        initial_weights_bips=initial_weights,
    )

    payload: dict[str, Any] = {
        "source_dataset": str(Path(args.dataset_path)),
        "chain_id": dataset.chain_id,
        "window": {
            "startTimestamp": dataset.window.start_timestamp,
            "endTimestamp": dataset.window.end_timestamp,
            "interval": dataset.window.interval,
        },
        "behavior_policy": args.policy,
        "initial_setup": args.initial_setup,
        "initial_total_assets": args.initial_total_assets,
        "initial_market_weights_bips": initial_weights,
        "reward_config": {
            "volatility_penalty_rate": args.volatility_penalty_rate,
            "volatility_window_steps": args.volatility_window_steps,
            "rebalance_materiality_bips": args.rebalance_materiality_bips,
        },
        "state_schema_version": STATE_SCHEMA_VERSION,
        "state_feature_names": rollout.state_feature_names,
        "action_feature_names": rollout.action_feature_names,
        "diagnostics": rollout.diagnostics,
        "transitions": rollout.transitions,
    }
    save_transition_records(args.output, payload)

    print(f"Saved {rollout.diagnostics['num_transitions']} transitions to {args.output}")
    print(json.dumps(rollout.diagnostics, indent=2))


if __name__ == "__main__":
    main()
