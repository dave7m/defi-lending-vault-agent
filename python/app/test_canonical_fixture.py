from __future__ import annotations

import json
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.policy_runtime import build_simulator_state_from_snapshot
from training.types import KNOWN_MARKET_IDS


class CanonicalFixtureValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixture_path = (
            Path(__file__).resolve().parents[2] / "fixtures" / "strategy_input" / "base_case.json"
        )

    def test_canonical_fixture_maps_into_python_simulator_state(self) -> None:
        payload = json.loads(self.fixture_path.read_text(encoding="utf-8"))

        state = build_simulator_state_from_snapshot(payload, list(KNOWN_MARKET_IDS))

        self.assertEqual(state.timestamp, payload["timestamp"])
        self.assertEqual(str(state.total_assets), payload["totalAssets"])
        self.assertEqual(sorted(state.market_features.keys()), sorted(KNOWN_MARKET_IDS))

        for market_id in KNOWN_MARKET_IDS:
            self.assertEqual(
                str(state.per_market_current_assets[market_id]),
                payload["perMarketCurrentAssets"][market_id],
            )
            market_payload = next(
                market for market in payload["markets"] if market["marketId"].lower() == market_id
            )
            self.assertEqual(
                int(state.market_features[market_id].supply_apy_bips),
                market_payload["supplyApyBips"],
            )
            self.assertEqual(
                int(state.market_features[market_id].borrow_apy_bips),
                market_payload["borrowApyBips"],
            )


if __name__ == "__main__":
    unittest.main()
