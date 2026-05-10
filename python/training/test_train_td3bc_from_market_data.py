from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch

    from training.dataset import save_transition_records
    from training.ml_dataset import build_transition_dataset
    from training.policies import load_td3bc_policy
    from training.td3bc import TD3BCAgent
    from training.train_td3bc_from_market_data import (
        iterate_minibatch_indices,
        load_or_generate_transition_payload,
        should_run_validation,
        train_for_epoch,
    )
    from training.transitions import (
        STATE_GAS_FEATURE_NAME,
        STATE_SCHEMA_VERSION,
        get_action_feature_names,
        get_state_feature_names,
    )
    from training.types import KNOWN_MARKET_IDS

    HAS_TORCH = True
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    HAS_TORCH = False


@unittest.skipUnless(HAS_TORCH, "torch is required for TD3-BC training tests")
class TrainTd3BcFromMarketDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset_path = (
            Path(__file__).resolve().parents[1] / "data" / "raw" / "morpho_market_dataset.json"
        )

    def test_iterate_minibatch_indices_handles_partial_last_batch(self) -> None:
        batches = iterate_minibatch_indices(dataset_size=10, batch_size=4)

        self.assertEqual([len(batch) for batch in batches], [4, 4, 2])
        flattened = torch.cat(batches).tolist()
        self.assertEqual(sorted(flattened), list(range(10)))

    def test_train_for_epoch_uses_multiple_train_step_calls(self) -> None:
        class FakeAgent:
            def __init__(self) -> None:
                self.batch_sizes: list[int] = []

            def train_step(self, *, state, action, reward, next_state, done):
                self.batch_sizes.append(int(state.shape[0]))
                return {
                    "critic1_loss": float(state.shape[0]),
                    "critic2_loss": float(state.shape[0]),
                    "actor_loss": float("nan"),
                    "bc_loss": float("nan"),
                    "lambda_coef": float("nan"),
                }

        agent = FakeAgent()
        train_tensor = torch.arange(30, dtype=torch.float32).reshape(10, 3)
        scalar_tensor = torch.arange(10, dtype=torch.float32).unsqueeze(-1)

        metrics = train_for_epoch(
            agent=agent,
            train_states=train_tensor,
            train_actions=train_tensor,
            train_rewards=scalar_tensor,
            train_next_states=train_tensor,
            train_dones=scalar_tensor,
            batch_size=4,
        )

        self.assertEqual(agent.batch_sizes, [4, 4, 2])
        self.assertEqual(metrics["critic1_loss"], (4 + 4 + 2) / 3)
        self.assertTrue(metrics["actor_loss"] != metrics["actor_loss"])

    def test_validation_runs_on_requested_cadence_and_final_epoch(self) -> None:
        flags = [should_run_validation(epoch, 5, 2) for epoch in range(5)]
        self.assertEqual(flags, [True, False, True, False, True])

    def test_gas_aware_state_features_and_normalization_are_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=Path(tmpdir) / "transitions.json",
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
            )

        feature_names = payload["state_feature_names"]
        self.assertEqual(feature_names[3], STATE_GAS_FEATURE_NAME)
        self.assertEqual(feature_names, get_state_feature_names(list(KNOWN_MARKET_IDS)))

        first_transition = payload["transitions"][0]
        first_state_vector = first_transition["state"]
        self.assertEqual(len(first_state_vector), len(feature_names))
        self.assertGreaterEqual(first_state_vector[3], 0.0)

        dataset = build_transition_dataset(payload)
        self.assertEqual(len(dataset.state_stats.mean), len(feature_names))
        self.assertEqual(len(dataset.states[0]), len(feature_names))

    def test_load_or_generate_transition_payload_rejects_stale_state_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "stale_transitions.json"
            save_transition_records(
                transitions_path,
                {
                    "state_schema_version": STATE_SCHEMA_VERSION - 1,
                    "state_feature_names": ["total_assets", "idle_assets", "idle_weight"],
                    "action_feature_names": get_action_feature_names(list(KNOWN_MARKET_IDS)),
                    "transitions": [],
                },
            )

            with self.assertRaisesRegex(ValueError, "state_schema_version"):
                load_or_generate_transition_payload(
                    dataset_path=self.dataset_path,
                    transitions_path=transitions_path,
                    policy_name="yield_chasing",
                    initial_setup="equal_weight",
                    initial_total_assets="1000",
                )

    def test_load_or_generate_transition_payload_rejects_removed_volatility_penalty_config(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "transitions.json"
            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
                volatility_window_steps=4,
            )
            self.assertEqual(payload["diagnostic_config"]["volatility_window_steps"], 4)
            self.assertNotIn("volatility_window_steps", payload["reward_config"])
            self.assertNotIn("volatility_penalty_rate", payload["reward_config"])

            stale_payload = dict(payload)
            stale_payload["reward_config"] = {
                **payload["reward_config"],
                "volatility_penalty_rate": "0",
            }
            save_transition_records(transitions_path, stale_payload)
            with self.assertRaisesRegex(ValueError, "volatility_penalty_rate"):
                load_or_generate_transition_payload(
                    dataset_path=self.dataset_path,
                    transitions_path=transitions_path,
                    policy_name="yield_chasing",
                    initial_setup="equal_weight",
                    initial_total_assets="1000",
                    volatility_window_steps=4,
                )

    def test_load_or_generate_transition_payload_rejects_mismatched_volatility_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "transitions.json"
            load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
                volatility_window_steps=4,
            )

            with self.assertRaisesRegex(ValueError, "volatility_window_steps"):
                load_or_generate_transition_payload(
                    dataset_path=self.dataset_path,
                    transitions_path=transitions_path,
                    policy_name="yield_chasing",
                    initial_setup="equal_weight",
                    initial_total_assets="1000",
                    volatility_window_steps=8,
                )

    def test_load_or_generate_transition_payload_can_regenerate_incompatible_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "transitions.json"
            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
                volatility_window_steps=4,
                rebalance_materiality_bips=10,
            )
            stale_payload = dict(payload)
            stale_payload["reward_config"] = {
                "volatility_penalty_rate": "0",
                "volatility_window_steps": 4,
            }
            save_transition_records(transitions_path, stale_payload)

            regenerated = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
                volatility_window_steps=4,
                rebalance_materiality_bips=10,
                regenerate_incompatible_transitions=True,
            )

        self.assertEqual(regenerated["reward_config"]["rebalance_materiality_bips"], 10)

    def test_checkpoint_metadata_requires_gas_aware_state_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "old_checkpoint.pt"
            market_ids = list(KNOWN_MARKET_IDS)
            old_state_feature_names = [
                name for name in get_state_feature_names(market_ids) if name != STATE_GAS_FEATURE_NAME
            ]
            action_feature_names = get_action_feature_names(market_ids)

            agent = TD3BCAgent(
                state_dim=len(old_state_feature_names),
                action_dim=len(action_feature_names),
                device="cpu",
            )
            agent.save(
                str(checkpoint_path),
                metadata={
                    "state_dim": len(old_state_feature_names),
                    "action_dim": len(action_feature_names),
                    "market_ids": market_ids,
                    "state_schema_version": STATE_SCHEMA_VERSION - 1,
                    "state_feature_names": old_state_feature_names,
                    "action_feature_names": action_feature_names,
                    "initial_total_assets": "1000",
                    "train_state_stats": {
                        "mean": [0.0] * len(old_state_feature_names),
                        "std": [1.0] * len(old_state_feature_names),
                    },
                },
            )

            with self.assertRaisesRegex(ValueError, "incompatible state schema version"):
                load_td3bc_policy(checkpoint_path)

    def test_gas_aware_checkpoint_loads_and_exposes_gas_feature_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            transitions_path = Path(tmpdir) / "transitions.json"
            checkpoint_path = Path(tmpdir) / "td3bc_policy.pt"

            payload = load_or_generate_transition_payload(
                dataset_path=self.dataset_path,
                transitions_path=transitions_path,
                policy_name="yield_chasing",
                initial_setup="equal_weight",
                initial_total_assets="1000",
            )
            state_feature_names = payload["state_feature_names"]
            action_feature_names = payload["action_feature_names"]
            agent = TD3BCAgent(
                state_dim=len(state_feature_names),
                action_dim=len(action_feature_names),
                device="cpu",
            )
            agent.save(
                str(checkpoint_path),
                metadata={
                    "state_dim": len(state_feature_names),
                    "action_dim": len(action_feature_names),
                    "market_ids": list(KNOWN_MARKET_IDS),
                    "state_schema_version": STATE_SCHEMA_VERSION,
                    "state_feature_names": state_feature_names,
                    "action_feature_names": action_feature_names,
                    "initial_total_assets": "1000",
                    "train_state_stats": {
                        "mean": [0.0] * len(state_feature_names),
                        "std": [1.0] * len(state_feature_names),
                    },
                },
            )

            policy = load_td3bc_policy(checkpoint_path)

            self.assertIn(STATE_GAS_FEATURE_NAME, policy.state_feature_names)
            self.assertEqual(policy.state_feature_names, get_state_feature_names(list(KNOWN_MARKET_IDS)))
            self.assertEqual(policy.action_feature_names, get_action_feature_names(list(KNOWN_MARKET_IDS)))
            self.assertEqual(policy.initial_total_assets, "1000")


if __name__ == "__main__":
    unittest.main()
