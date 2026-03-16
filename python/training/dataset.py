from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class HistoricalMarketSnapshot:
    marketId: str
    supplyApyBips: int
    borrowApyBips: int
    utilizationBips: int
    totalSupplyAssets: str
    totalBorrowAssets: str
    vaultAllocationAssets: str


@dataclass
class HistoricalSnapshot:
    chainId: int
    vaultAddress: str
    timestamp: int
    gasPriceWei: str
    assetDecimals: int | None
    totalAssets: str
    perMarketCurrentAssets: dict[str, str]
    markets: list[HistoricalMarketSnapshot]


def parse_snapshot(raw: dict[str, Any]) -> HistoricalSnapshot:
    markets = [
        HistoricalMarketSnapshot(
            marketId=market["marketId"],
            supplyApyBips=int(market.get("supplyApyBips", 0)),
            borrowApyBips=int(market.get("borrowApyBips", 0)),
            utilizationBips=int(market["utilizationBips"]),
            totalSupplyAssets=str(market["totalSupplyAssets"]),
            totalBorrowAssets=str(market["totalBorrowAssets"]),
            vaultAllocationAssets=str(market["vaultAllocationAssets"]),
        )
        for market in raw["markets"]
    ]

    return HistoricalSnapshot(
        chainId=int(raw["chainId"]),
        vaultAddress=str(raw["vaultAddress"]),
        timestamp=int(raw["timestamp"]),
        gasPriceWei=str(raw.get("gasPriceWei", "0")),
        assetDecimals=raw.get("assetDecimals"),
        totalAssets=str(raw["totalAssets"]),
        perMarketCurrentAssets={
            str(k): str(v) for k, v in raw["perMarketCurrentAssets"].items()
        },
        markets=markets,
    )


def load_snapshots_from_json(path: str | Path) -> list[HistoricalSnapshot]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, list):
        raise ValueError("Expected JSON file to contain a list of snapshots")

    snapshots = [parse_snapshot(item) for item in raw_data]
    snapshots.sort(key=lambda s: s.timestamp)
    return snapshots


def save_snapshots_to_json(path: str | Path, snapshots: list[HistoricalSnapshot]) -> None:
    path = Path(path)

    serializable = []
    for snapshot in snapshots:
        serializable.append(
            {
                "chainId": snapshot.chainId,
                "vaultAddress": snapshot.vaultAddress,
                "timestamp": snapshot.timestamp,
                "gasPriceWei": snapshot.gasPriceWei,
                "assetDecimals": snapshot.assetDecimals,
                "totalAssets": snapshot.totalAssets,
                "perMarketCurrentAssets": snapshot.perMarketCurrentAssets,
                "markets": [
                    {
                        "marketId": market.marketId,
                        "supplyApyBips": market.supplyApyBips,
                        "borrowApyBips": market.borrowApyBips,
                        "utilizationBips": market.utilizationBips,
                        "totalSupplyAssets": market.totalSupplyAssets,
                        "totalBorrowAssets": market.totalBorrowAssets,
                        "vaultAllocationAssets": market.vaultAllocationAssets,
                    }
                    for market in snapshot.markets
                ],
            }
        )

    with path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)