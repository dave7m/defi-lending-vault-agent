from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
import warnings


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


@dataclass
class MarketDatasetWindow:
    start_timestamp: int
    end_timestamp: int
    interval: str


@dataclass
class MarketDataset:
    chain_id: int
    window: MarketDatasetWindow
    rows: list[dict[str, Any]]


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


def load_market_dataset_from_json(path: str | Path) -> MarketDataset:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, dict):
        raise ValueError("Expected market dataset JSON to contain an object")

    rows = raw_data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected market dataset JSON to contain non-empty rows")

    rows = sorted(rows, key=lambda row: int(row["timestamp"]))

    window = raw_data.get("window", {})
    return MarketDataset(
        chain_id=int(raw_data.get("chainId", 0)),
        window=MarketDatasetWindow(
            start_timestamp=int(window.get("startTimestamp", rows[0]["timestamp"])),
            end_timestamp=int(window.get("endTimestamp", rows[-1]["timestamp"])),
            interval=str(window.get("interval", "UNKNOWN")),
        ),
        rows=rows,
    )


def load_gas_price_series_from_market_dataset(path: str | Path) -> dict[int, Decimal]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if not isinstance(raw_data, dict):
        raise ValueError("Expected market dataset JSON to contain an object")

    rows = raw_data.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected market dataset JSON to contain non-empty rows")

    gas_price_by_timestamp: dict[int, Decimal] = {}
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Expected dataset row {index} to be an object")

        timestamp = int(row["timestamp"])
        gas = row.get("gas")
        if not isinstance(gas, dict):
            continue

        raw_gas_price = gas.get("gasPriceWeiP50")
        if raw_gas_price in (None, ""):
            continue

        try:
            gas_price_by_timestamp[timestamp] = Decimal(str(raw_gas_price))
        except (InvalidOperation, ValueError) as error:
            raise ValueError(
                f"Invalid gasPriceWeiP50 at timestamp {timestamp}: {raw_gas_price}"
            ) from error

    if not gas_price_by_timestamp:
        warnings.warn(
            "No usable gasPriceWeiP50 values found in market dataset; simulator will fall back to zero gas.",
            stacklevel=2,
        )

    return gas_price_by_timestamp


def load_transition_records(path: str | Path) -> dict[str, Any]:
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        raw_data = json.load(f)

    if isinstance(raw_data, list):
        return {"transitions": raw_data}

    if not isinstance(raw_data, dict):
        raise ValueError("Expected transition dataset JSON to be a list or object")

    transitions = raw_data.get("transitions")
    if not isinstance(transitions, list):
        raise ValueError("Transition dataset JSON must contain a transitions list")

    return raw_data


def save_transition_records(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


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
