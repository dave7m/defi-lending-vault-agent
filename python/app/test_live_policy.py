from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch

    from app.main import plan
    from app.model_inference import reset_policy_model
    from app.schemas import MarketSnapshot, Snapshot
    from training.policies import load_td3bc_policy
    from training.policy_runtime import build_simulator_state_from_snapshot
    from training.td3bc import TD3BCAgent
    from training.transitions import (
        STATE_SCHEMA_VERSION,
        get_action_feature_names,
        get_state_feature_names,
        state_to_vector,
    )
    from training.types import KNOWN_MARKET_IDS

    HAS_TORCH = True
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    HAS_TORCH = False

@unittest.skipUnless(HAS_TORCH, "torch is required for live policy tests")
class LiveLearnedPolicyTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tempdir = tempfile.TemporaryDirectory()
        self.tmpdir = Path(self._tempdir.name)
        self.previous_checkpoint_path = os.environ.get("POLICY_CHECKPOINT_PATH")

    def tearDown(self) -> None:
        reset_policy_model()
        if self.previous_checkpoint_path is None:
            os.environ.pop("POLICY_CHECKPOINT_PATH", None)
        else:
            os.environ["POLICY_CHECKPOINT_PATH"] = self.previous_checkpoint_path
        self._tempdir.cleanup()

    def test_snapshot_inference_matches_offline_policy_path(self) -> None:
        checkpoint_path = self._write_uniform_checkpoint()
        snapshot = self._make_snapshot()
        policy = load_td3bc_policy(checkpoint_path)

        state = build_simulator_state_from_snapshot(snapshot, list(KNOWN_MARKET_IDS))
        offline_target_weights = policy.predict_target_weights_for_state(state)
        live_target_weights = policy.predict_target_weights(snapshot)

        self.assertEqual(live_target_weights, offline_target_weights)
        self.assertEqual(len(state_to_vector(state, list(KNOWN_MARKET_IDS))), policy.state_dim)
        self.assertEqual(
            live_target_weights,
            {
                KNOWN_MARKET_IDS[0]: 2500,
                KNOWN_MARKET_IDS[1]: 2500,
                KNOWN_MARKET_IDS[2]: 2500,
                "0xidle": 2500,
            },
        )

    def test_plan_returns_learned_policy_output(self) -> None:
        os.environ["POLICY_CHECKPOINT_PATH"] = str(self._write_uniform_checkpoint())
        reset_policy_model()

        response = plan(self._make_snapshot())

        self.assertEqual(
            response.targetWeightsBips,
            {
                KNOWN_MARKET_IDS[0]: 2500,
                KNOWN_MARKET_IDS[1]: 2500,
                KNOWN_MARKET_IDS[2]: 2500,
                "0xidle": 2500,
            },
        )

    def test_plan_fails_explicitly_for_invalid_checkpoint(self) -> None:
        os.environ["POLICY_CHECKPOINT_PATH"] = str(self._write_invalid_checkpoint_missing_stats())
        reset_policy_model()

        with self.assertRaises(HTTPException) as ctx:
            plan(self._make_snapshot())

        self.assertEqual(ctx.exception.status_code, 500)
        self.assertIn("invalid learned-policy checkpoint", str(ctx.exception.detail))

    def test_plan_rejects_snapshot_market_mismatch(self) -> None:
        os.environ["POLICY_CHECKPOINT_PATH"] = str(self._write_uniform_checkpoint())
        reset_policy_model()

        mismatched_snapshot = self._make_snapshot(market_ids=list(KNOWN_MARKET_IDS[:2]))
        with self.assertRaises(HTTPException) as ctx:
            plan(mismatched_snapshot)

        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("snapshot markets do not match checkpoint market_ids", str(ctx.exception.detail))

    def _write_uniform_checkpoint(self) -> Path:
        state_feature_names = get_state_feature_names(list(KNOWN_MARKET_IDS))
        action_feature_names = get_action_feature_names(list(KNOWN_MARKET_IDS))
        checkpoint_path = self.tmpdir / "td3bc_policy.pt"

        agent = TD3BCAgent(
            state_dim=len(state_feature_names),
            action_dim=len(action_feature_names),
            device="cpu",
        )
        for module in (
            agent.actor,
            agent.actor_target,
            agent.critic1,
            agent.critic1_target,
            agent.critic2,
            agent.critic2_target,
        ):
            for parameter in module.parameters():
                parameter.data.zero_()

        agent.save(
            str(checkpoint_path),
            metadata={
                "state_dim": len(state_feature_names),
                "action_dim": len(action_feature_names),
                "market_ids": list(KNOWN_MARKET_IDS),
                "state_schema_version": STATE_SCHEMA_VERSION,
                "state_feature_names": state_feature_names,
                "action_feature_names": action_feature_names,
                "train_state_stats": {
                    "mean": [0.0] * len(state_feature_names),
                    "std": [1.0] * len(state_feature_names),
                },
            },
        )
        return checkpoint_path

    def _write_invalid_checkpoint_missing_stats(self) -> Path:
        state_feature_names = get_state_feature_names(list(KNOWN_MARKET_IDS))
        action_feature_names = get_action_feature_names(list(KNOWN_MARKET_IDS))
        checkpoint_path = self.tmpdir / "invalid_policy.pt"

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
            },
        )
        return checkpoint_path

    def _make_snapshot(self, market_ids: list[str] | None = None) -> Snapshot:
        active_market_ids = market_ids or list(KNOWN_MARKET_IDS)
        current_assets = ["400", "300", "200"]
        supply_assets = ["1000", "900", "800"]
        borrow_assets = ["500", "450", "400"]
        supply_apys = [320, 280, 240]
        borrow_apys = [410, 360, 330]
        utilizations = [5000, 5200, 5100]

        markets = [
            MarketSnapshot(
                marketId=market_id,
                supplyApyBips=supply_apys[index],
                borrowApyBips=borrow_apys[index],
                utilizationBips=utilizations[index],
                totalSupplyAssets=supply_assets[index],
                totalBorrowAssets=borrow_assets[index],
                vaultAllocationAssets=current_assets[index],
            )
            for index, market_id in enumerate(active_market_ids)
        ]

        return Snapshot(
            chainId=8453,
            vaultAddress="0x1111111111111111111111111111111111111111",
            timestamp=1_710_000_000,
            gasPriceWei="0",
            totalAssets="1000",
            perMarketCurrentAssets={
                market_id: current_assets[index]
                for index, market_id in enumerate(active_market_ids)
            },
            markets=markets,
        )


if __name__ == "__main__":
    unittest.main()
