from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "python/data/raw/morpho_market_dataset.json"
HISTORY_PATH = PROJECT_ROOT / "python/data/raw/morpho_market_history.json"
OUTPUT_DIR = PROJECT_ROOT / "python/data/plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MARKET_NAMES = {
    "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": "yoUSD / USDC",
    "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": "WETH / USDC",
    "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": "cbBTC / USDC",
}


@dataclass(frozen=True)
class SeriesDefinition:
    filename: str
    title: str
    y_label: str
    value_getter: Callable[[dict[str, Any]], float | None]
    use_log_scale: bool = False


def main() -> None:
    try:
        dataset = load_json_file(DATASET_PATH)
        history = load_json_file(HISTORY_PATH)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    validate_inputs(dataset, history)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    generated_files: list[Path] = []
    for definition in build_series_definitions():
        output_path = OUTPUT_DIR / definition.filename
        plot_metric(dataset, definition, output_path)
        generated_files.append(output_path)

    print("Generated plot files:")
    for path in generated_files:
        print(path)


def load_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required input file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Malformed JSON in {path}: {error}") from error

    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")

    return data


def validate_inputs(dataset: dict[str, Any], history: dict[str, Any]) -> None:
    rows = dataset.get("rows")
    markets = history.get("markets")

    if not isinstance(rows, list):
        raise ValueError(f"Expected 'rows' to be a list in {DATASET_PATH}")

    if not isinstance(markets, dict):
        raise ValueError(f"Expected 'markets' to be an object in {HISTORY_PATH}")

    missing_market_ids = [market_id for market_id in MARKET_NAMES if market_id not in markets]
    if missing_market_ids:
        raise ValueError(f"Missing markets in raw history file: {', '.join(missing_market_ids)}")


def build_series_definitions() -> list[SeriesDefinition]:
    return [
        SeriesDefinition(
            filename="supply_apy_bips.png",
            title="Morpho Supply APY",
            y_label="Basis points",
            value_getter=lambda market: read_numeric_field(market, "supplyApyBips"),
        ),
        SeriesDefinition(
            filename="borrow_apy_bips.png",
            title="Morpho Borrow APY",
            y_label="Basis points",
            value_getter=lambda market: read_numeric_field(market, "borrowApyBips"),
        ),
        SeriesDefinition(
            filename="utilization_bips.png",
            title="Morpho Utilization",
            y_label="Basis points",
            value_getter=lambda market: read_numeric_field(market, "utilizationBips"),
        ),
        SeriesDefinition(
            filename="total_supply_assets.png",
            title="Morpho Total Supply Assets",
            y_label="Asset quantity",
            value_getter=lambda market: read_decimal_field(market, "totalSupplyAssets"),
            use_log_scale=True,
        ),
        SeriesDefinition(
            filename="total_borrow_assets.png",
            title="Morpho Total Borrow Assets",
            y_label="Asset quantity",
            value_getter=lambda market: read_decimal_field(market, "totalBorrowAssets"),
            use_log_scale=True,
        ),
        SeriesDefinition(
            filename="apy_spread_bips.png",
            title="Morpho APY Spread",
            y_label="Basis points",
            value_getter=compute_apy_spread_bips,
        ),
    ]


def plot_metric(dataset: dict[str, Any], definition: SeriesDefinition, output_path: Path) -> None:
    rows = dataset.get("rows", [])
    figure, axis = plt.subplots(figsize=(12, 6))

    for market_id, market_name in MARKET_NAMES.items():
        timestamps: list[datetime] = []
        values: list[float | None] = []

        for row in rows:
            if not isinstance(row, dict):
                continue

            timestamp = row.get("timestamp")
            markets = row.get("markets")
            if not isinstance(timestamp, int) or not isinstance(markets, dict):
                continue

            market_entry = markets.get(market_id)
            if not isinstance(market_entry, dict):
                timestamps.append(unix_to_utc_datetime(timestamp))
                values.append(None)
                continue

            timestamps.append(unix_to_utc_datetime(timestamp))
            values.append(definition.value_getter(market_entry))

        axis.plot(timestamps, values, label=market_name)

    axis.set_title(definition.title)
    axis.set_xlabel("Timestamp (UTC)")
    axis.set_ylabel(definition.y_label)
    if definition.use_log_scale:
        axis.set_yscale("log")
    axis.legend()
    axis.grid(True, alpha=0.3)
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d", tz=timezone.utc))
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def unix_to_utc_datetime(timestamp: int) -> datetime:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


def read_numeric_field(market: dict[str, Any], field_name: str) -> float | None:
    value = market.get(field_name)
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    raise ValueError(f"Expected numeric field '{field_name}' to be int, float, or null")


def read_decimal_field(market: dict[str, Any], field_name: str) -> float | None:
    value = market.get(field_name)
    if value is None:
        return None

    if not isinstance(value, str):
        raise ValueError(f"Expected field '{field_name}' to be string or null")

    try:
        decimal_value = Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"Invalid decimal value for '{field_name}': {value}") from error

    return float(decimal_value)


def compute_apy_spread_bips(market: dict[str, Any]) -> float | None:
    supply_apy = read_numeric_field(market, "supplyApyBips")
    borrow_apy = read_numeric_field(market, "borrowApyBips")

    if supply_apy is None or borrow_apy is None:
        return None

    return supply_apy - borrow_apy


if __name__ == "__main__":
    main()
