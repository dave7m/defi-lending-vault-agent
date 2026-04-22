from __future__ import annotations

import unittest
from decimal import Decimal
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.canonical_policy_snapshot import build_canonical_policy_snapshot
from training.types import MarketFeatures, SimulatorState, KNOWN_MARKET_IDS


class CanonicalPolicySnapshotTest(unittest.TestCase):
    def test_builds_canonical_snapshot_from_simulator_state(self) -> None:
        state = SimulatorState(
            timestamp=1710003600,
            total_assets=Decimal("1000001.9"),
            idle_assets=Decimal("250000.1"),
            idle_weight_bips=2500,
            gas_price_wei=Decimal("123456789"),
            per_market_current_assets={
                KNOWN_MARKET_IDS[0]: Decimal("350000.9"),
                KNOWN_MARKET_IDS[1]: Decimal("250000.4"),
                KNOWN_MARKET_IDS[2]: Decimal("150000.5"),
            },
            per_market_current_weights_bips={
                KNOWN_MARKET_IDS[0]: 3500,
                KNOWN_MARKET_IDS[1]: 2500,
                KNOWN_MARKET_IDS[2]: 1500,
            },
            market_features={
                KNOWN_MARKET_IDS[0]: MarketFeatures(
                    market_id=KNOWN_MARKET_IDS[0],
                    supply_apy_bips=420,
                    borrow_apy_bips=560,
                    utilization_bips=6500,
                    total_supply_assets=Decimal("5000000.9"),
                    total_borrow_assets=Decimal("3250000.2"),
                ),
                KNOWN_MARKET_IDS[1]: MarketFeatures(
                    market_id=KNOWN_MARKET_IDS[1],
                    supply_apy_bips=520,
                    borrow_apy_bips=700,
                    utilization_bips=8000,
                    total_supply_assets=Decimal("3000000.7"),
                    total_borrow_assets=Decimal("2400000.4"),
                ),
                KNOWN_MARKET_IDS[2]: MarketFeatures(
                    market_id=KNOWN_MARKET_IDS[2],
                    supply_apy_bips=300,
                    borrow_apy_bips=430,
                    utilization_bips=5500,
                    total_supply_assets=Decimal("8000000.8"),
                    total_borrow_assets=Decimal("4400000.6"),
                ),
            },
        )

        snapshot = build_canonical_policy_snapshot(state)

        self.assertEqual(snapshot["chainId"], 8453)
        self.assertEqual(snapshot["timestamp"], state.timestamp)
        self.assertEqual(snapshot["totalAssets"], "1000001")
        self.assertEqual(
            snapshot["perMarketCurrentAssets"][KNOWN_MARKET_IDS[0]],
            "350000",
        )
        self.assertEqual(snapshot["marketDefaults"]["adapterAddress"], "0x2222222222222222222222222222222222222222")
        self.assertEqual(
            [market["marketId"] for market in snapshot["markets"]],
            list(KNOWN_MARKET_IDS),
        )
        self.assertEqual(snapshot["markets"][1]["supplyApyBips"], 520)
        self.assertEqual(snapshot["markets"][2]["borrowApyBips"], 430)


if __name__ == "__main__":
    unittest.main()
