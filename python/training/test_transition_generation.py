from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.dataset import load_market_dataset_from_json, load_transition_records, save_transition_records
from training.ml_dataset import (
    build_transition_dataset,
    build_transition_dataset_splits,
    chronological_split_transitions,
)
from training.simulator import MarketDrivenVaultSimulator
from training.transitions import generate_transition_rollout, make_equal_weight_policy
from training.types import KNOWN_MARKET_IDS


class TransitionGenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_path = (
            Path(__file__).resolve().parents[1] / "data" / "raw" / "morpho_market_dataset.json"
        )
        cls.market_dataset = load_market_dataset_from_json(cls.dataset_path)
        simulator = MarketDrivenVaultSimulator.from_json_dataset(
            cls.dataset_path,
            market_ids=KNOWN_MARKET_IDS,
            initial_total_assets="1000",
        )
        cls.rollout = generate_transition_rollout(
            simulator=simulator,
            policy_fn=make_equal_weight_policy(),
            initial_total_assets="1000",
            initial_weights_bips={},
        )
        cls.payload = {
            "transitions": cls.rollout.transitions,
            "diagnostics": cls.rollout.diagnostics,
            "state_feature_names": cls.rollout.state_feature_names,
            "action_feature_names": cls.rollout.action_feature_names,
        }

    def test_transition_count_matches_timeline_length_minus_one(self) -> None:
        expected = len(self.market_dataset.rows) - 1
        self.assertEqual(len(self.rollout.transitions), expected)
        self.assertEqual(self.rollout.diagnostics["num_transitions"], expected)

    def test_state_and_action_shapes_are_stable(self) -> None:
        state_dim = len(self.rollout.state_feature_names)
        action_dim = len(self.rollout.action_feature_names)

        self.assertEqual(state_dim, 25)
        self.assertEqual(action_dim, 4)
        self.assertEqual(self.rollout.state_feature_names[3], "gas_price_wei")

        for transition in self.rollout.transitions[:50]:
            self.assertEqual(len(transition["state"]), state_dim)
            self.assertEqual(len(transition["next_state"]), state_dim)
            self.assertEqual(len(transition["action"]), action_dim)
            self.assertGreaterEqual(transition["state"][3], 0.0)
            self.assertGreaterEqual(transition["next_state"][3], 0.0)

    def test_chronological_split_is_correct(self) -> None:
        train, val, test = chronological_split_transitions(self.rollout.transitions)

        self.assertEqual(len(train) + len(val) + len(test), len(self.rollout.transitions))
        self.assertLessEqual(train[-1]["timestamp"], val[0]["timestamp"])
        self.assertLessEqual(val[-1]["timestamp"], test[0]["timestamp"])

        splits = build_transition_dataset_splits(self.payload)
        self.assertEqual(len(splits.train.states), len(train))
        self.assertEqual(len(splits.validation.states), len(val))
        self.assertEqual(len(splits.test.states), len(test))
        self.assertLessEqual(max(splits.train.timestamps), min(splits.validation.timestamps))
        self.assertLessEqual(max(splits.validation.timestamps), min(splits.test.timestamps))

    def test_no_nans_or_infinities_appear(self) -> None:
        dataset = build_transition_dataset(self.payload)

        for collection in (
            dataset.states,
            dataset.actions,
            dataset.next_states,
        ):
            for vector in collection[:100]:
                for value in vector:
                    self.assertTrue(math.isfinite(float(value)))

        for reward in dataset.rewards[:100]:
            self.assertTrue(math.isfinite(float(reward)))
        for done in dataset.dones[:100]:
            self.assertTrue(math.isfinite(float(done)))

    def test_saved_payload_is_consumable_by_dataset_loader(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "transitions.json"
            save_transition_records(output_path, self.payload)
            loaded = load_transition_records(output_path)
            dataset = build_transition_dataset(loaded)

        self.assertEqual(len(dataset.states), len(self.rollout.transitions))
        self.assertEqual(len(dataset.actions[0]), len(self.rollout.action_feature_names))

    def test_reward_breakdown_excludes_penalty_terms(self) -> None:
        reward_breakdown = self.rollout.transitions[0]["info"]["reward_breakdown"]
        self.assertNotIn("volatility_penalty", reward_breakdown)
        self.assertNotIn("turnover_penalty", reward_breakdown)


if __name__ == "__main__":
    unittest.main()
