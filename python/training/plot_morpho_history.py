from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_PATH = PROJECT_ROOT / "python/data/raw/morpho_market_dataset.json"
HISTORY_PATH = PROJECT_ROOT / "python/data/raw/morpho_market_history.json"
OUTPUT_BASE_DIR = PROJECT_ROOT / "python/data/plots/market_dataset"
RATES_DIR = OUTPUT_BASE_DIR / "rates"
MARKET_SIZE_DIR = OUTPUT_BASE_DIR / "market_size"
GAS_DIR = OUTPUT_BASE_DIR / "gas"
DERIVED_DIR = OUTPUT_BASE_DIR / "derived"
USDC_BASE_UNITS = Decimal("1e6")

MARKET_NAMES = {
    "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": "yoUSD / USDC",
    "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": "WETH / USDC",
    "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": "cbBTC / USDC",
}


@dataclass(frozen=True)
class MultiSeriesDefinition:
    output_dir: Path
    filename: str
    title: str
    y_label: str
    value_getter: Callable[[dict[str, Any]], float | None]
    use_log_scale: bool = False


@dataclass(frozen=True)
class SingleSeriesDefinition:
    output_dir: Path
    filename: str
    title: str
    y_label: str
    value_getter: Callable[[dict[str, Any], dict[str, dict[str, Any]]], float | None]
    use_log_scale: bool = False


def main() -> None:
    try:
        dataset = load_json_file(DATASET_PATH)
        history = load_json_file(HISTORY_PATH)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        raise SystemExit(1) from error

    validate_inputs(dataset, history)
    create_output_dirs([RATES_DIR, MARKET_SIZE_DIR, GAS_DIR, DERIVED_DIR])

    generated_files: list[Path] = []
    for definition in build_multi_series_definitions():
        output_path = definition.output_dir / definition.filename
        plot_market_series(dataset, definition, output_path)
        generated_files.append(output_path)

    for definition in build_single_series_definitions():
        output_path = definition.output_dir / definition.filename
        plot_single_series(dataset, definition, output_path)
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


def create_output_dirs(paths: Iterable[Path]) -> None:
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)


def build_multi_series_definitions() -> list[MultiSeriesDefinition]:
    return [
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="supply_apy_bips.png",
            title="Morpho Supply APY (Bips)",
            y_label="Basis points",
            value_getter=lambda market: read_numeric_field(market, "supplyApyBips"),
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="borrow_apy_bips.png",
            title="Morpho Borrow APY (Bips)",
            y_label="Basis points",
            value_getter=lambda market: read_numeric_field(market, "borrowApyBips"),
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="utilization_bips.png",
            title="Morpho Utilization (Bips)",
            y_label="Basis points",
            value_getter=lambda market: read_numeric_field(market, "utilizationBips"),
        ),
        MultiSeriesDefinition(
            output_dir=MARKET_SIZE_DIR,
            filename="total_supply_assets.png",
            title="Morpho Total Supply Assets (USDC)",
            y_label="Supplied assets (USDC)",
            value_getter=lambda market: read_usdc_asset_field(market, "totalSupplyAssets"),
            use_log_scale=True,
        ),
        MultiSeriesDefinition(
            output_dir=MARKET_SIZE_DIR,
            filename="total_borrow_assets.png",
            title="Morpho Total Borrow Assets (USDC)",
            y_label="Borrowed assets (USDC)",
            value_getter=lambda market: read_usdc_asset_field(market, "totalBorrowAssets"),
            use_log_scale=True,
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="apy_spread_bips.png",
            title="Morpho APY Spread (Bips)",
            y_label="Basis points",
            value_getter=compute_apy_spread_bips,
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="supply_apy_percent.png",
            title="Morpho Supply APY (%)",
            y_label="Percent",
            value_getter=lambda market: bips_to_percent(read_numeric_field(market, "supplyApyBips")),
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="borrow_apy_percent.png",
            title="Morpho Borrow APY (%)",
            y_label="Percent",
            value_getter=lambda market: bips_to_percent(read_numeric_field(market, "borrowApyBips")),
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="utilization_percent.png",
            title="Morpho Utilization (%)",
            y_label="Percent",
            value_getter=lambda market: bips_to_percent(read_numeric_field(market, "utilizationBips")),
        ),
        MultiSeriesDefinition(
            output_dir=RATES_DIR,
            filename="apy_spread_percent.png",
            title="Morpho APY Spread (%)",
            y_label="Percent",
            value_getter=lambda market: bips_to_percent(compute_apy_spread_bips(market)),
        ),
        MultiSeriesDefinition(
            output_dir=DERIVED_DIR,
            filename="borrow_to_supply_ratio.png",
            title="Borrow To Supply Ratio (%)",
            y_label="Percent",
            value_getter=compute_borrow_to_supply_ratio_percent,
        ),
        MultiSeriesDefinition(
            output_dir=DERIVED_DIR,
            filename="market_share_of_tracked_supply.png",
            title="Market Share Of Tracked Supply (%)",
            y_label="Percent",
            value_getter=lambda market: read_cached_float(market, "_trackedSupplySharePercent"),
        ),
        MultiSeriesDefinition(
            output_dir=DERIVED_DIR,
            filename="market_share_of_tracked_borrow.png",
            title="Market Share Of Tracked Borrow (%)",
            y_label="Percent",
            value_getter=lambda market: read_cached_float(market, "_trackedBorrowSharePercent"),
        ),
    ]


def build_single_series_definitions() -> list[SingleSeriesDefinition]:
    return [
        SingleSeriesDefinition(
            output_dir=GAS_DIR,
            filename="gas_price_gwei_p50.png",
            title="Base Gas Price p50 (Gwei)",
            y_label="Gwei",
            value_getter=lambda row, _: read_gas_numeric_field(row, "gasPriceGweiP50"),
        ),
        SingleSeriesDefinition(
            output_dir=GAS_DIR,
            filename="base_fee_gwei.png",
            title="Base Fee (Gwei)",
            y_label="Gwei",
            value_getter=lambda row, _: read_gas_decimal_gwei_field(row, "baseFeePerGasWei"),
        ),
        SingleSeriesDefinition(
            output_dir=GAS_DIR,
            filename="priority_fee_gwei_p50.png",
            title="Priority Fee p50 (Gwei)",
            y_label="Gwei",
            value_getter=lambda row, _: read_gas_decimal_gwei_field(row, "priorityFeePerGasWeiP50"),
        ),
        SingleSeriesDefinition(
            output_dir=MARKET_SIZE_DIR,
            filename="total_tracked_supply_assets.png",
            title="Total Tracked Supply Assets (USDC)",
            y_label="Supplied assets (USDC)",
            value_getter=lambda _, row_markets: sum_market_field_usdc(row_markets, "totalSupplyAssets"),
            use_log_scale=True,
        ),
        SingleSeriesDefinition(
            output_dir=MARKET_SIZE_DIR,
            filename="total_tracked_borrow_assets.png",
            title="Total Tracked Borrow Assets (USDC)",
            y_label="Borrowed assets (USDC)",
            value_getter=lambda _, row_markets: sum_market_field_usdc(row_markets, "totalBorrowAssets"),
            use_log_scale=True,
        ),
    ]


def plot_market_series(
    dataset: dict[str, Any],
    definition: MultiSeriesDefinition,
    output_path: Path,
) -> None:
    rows = dataset.get("rows", [])
    figure, axis = plt.subplots(figsize=(12, 6))

    for market_id, market_name in MARKET_NAMES.items():
        timestamps: list[datetime] = []
        values: list[float | None] = []

        for row in rows:
            if not isinstance(row, dict):
                continue

            timestamp = row.get("timestamp")
            row_markets = get_row_markets(row)
            if not isinstance(timestamp, int) or row_markets is None:
                continue

            market_entry = row_markets.get(market_id)
            if market_entry is None:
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
    finalize_figure(figure, axis, output_path, include_legend=True)


def plot_single_series(
    dataset: dict[str, Any],
    definition: SingleSeriesDefinition,
    output_path: Path,
) -> None:
    rows = dataset.get("rows", [])
    timestamps: list[datetime] = []
    values: list[float | None] = []

    for row in rows:
        if not isinstance(row, dict):
            continue

        timestamp = row.get("timestamp")
        row_markets = get_row_markets(row)
        if not isinstance(timestamp, int) or row_markets is None:
            continue

        timestamps.append(unix_to_utc_datetime(timestamp))
        values.append(definition.value_getter(row, row_markets))

    figure, axis = plt.subplots(figsize=(12, 6))
    axis.plot(timestamps, values)
    axis.set_title(definition.title)
    axis.set_xlabel("Timestamp (UTC)")
    axis.set_ylabel(definition.y_label)
    if definition.use_log_scale:
        axis.set_yscale("log")
    finalize_figure(figure, axis, output_path, include_legend=False)


def finalize_figure(
    figure: plt.Figure,
    axis: plt.Axes,
    output_path: Path,
    *,
    include_legend: bool,
) -> None:
    if include_legend:
        axis.legend()
    axis.grid(True, alpha=0.3)
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d", tz=timezone.utc))
    figure.autofmt_xdate()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def get_row_markets(row: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    raw_markets = row.get("markets")
    if not isinstance(raw_markets, dict):
        return None

    normalized_markets: dict[str, dict[str, Any]] = {}
    total_tracked_supply = Decimal("0")
    total_tracked_borrow = Decimal("0")

    for market_id in MARKET_NAMES:
        raw_market = raw_markets.get(market_id)
        if not isinstance(raw_market, dict):
            continue
        normalized_markets[market_id] = raw_market
        total_tracked_supply += read_decimal_field_as_decimal(raw_market, "totalSupplyAssets")
        total_tracked_borrow += read_decimal_field_as_decimal(raw_market, "totalBorrowAssets")

    for market_id, market in normalized_markets.items():
        total_supply = read_decimal_field_as_decimal(market, "totalSupplyAssets")
        total_borrow = read_decimal_field_as_decimal(market, "totalBorrowAssets")
        market["_trackedSupplySharePercent"] = ratio_to_percent(total_supply, total_tracked_supply)
        market["_trackedBorrowSharePercent"] = ratio_to_percent(total_borrow, total_tracked_borrow)

    return normalized_markets


def unix_to_utc_datetime(timestamp: int) -> datetime:
    return datetime.fromtimestamp(timestamp, tz=timezone.utc)


def read_numeric_field(market: dict[str, Any], field_name: str) -> float | None:
    value = market.get(field_name)
    if value is None:
        return None

    if isinstance(value, (int, float)):
        return float(value)

    raise ValueError(f"Expected numeric field '{field_name}' to be int, float, or null")


def read_cached_float(market: dict[str, Any], field_name: str) -> float | None:
    value = market.get(field_name)
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"Expected cached numeric field '{field_name}' to be int, float, or null")


def read_decimal_field(market: dict[str, Any], field_name: str) -> float | None:
    decimal_value = read_decimal_field_as_optional_decimal(market, field_name)
    if decimal_value is None:
        return None
    return float(decimal_value)


def read_usdc_asset_field(market: dict[str, Any], field_name: str) -> float | None:
    decimal_value = read_decimal_field_as_optional_decimal(market, field_name)
    if decimal_value is None:
        return None
    return float(decimal_value / USDC_BASE_UNITS)


def read_decimal_field_as_decimal(market: dict[str, Any], field_name: str) -> Decimal:
    decimal_value = read_decimal_field_as_optional_decimal(market, field_name)
    if decimal_value is None:
        raise ValueError(f"Expected field '{field_name}' to be string and present")
    return decimal_value


def read_decimal_field_as_optional_decimal(market: dict[str, Any], field_name: str) -> Decimal | None:
    value = market.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Expected field '{field_name}' to be string or null")
    try:
        return Decimal(value)
    except InvalidOperation as error:
        raise ValueError(f"Invalid decimal value for '{field_name}': {value}") from error


def bips_to_percent(value_bips: float | None) -> float | None:
    if value_bips is None:
        return None
    return value_bips / 100.0


def ratio_to_percent(numerator: Decimal, denominator: Decimal) -> float | None:
    if denominator <= 0:
        return None
    return float((numerator / denominator) * Decimal("100"))


def compute_apy_spread_bips(market: dict[str, Any]) -> float | None:
    supply_apy = read_numeric_field(market, "supplyApyBips")
    borrow_apy = read_numeric_field(market, "borrowApyBips")

    if supply_apy is None or borrow_apy is None:
        return None

    return borrow_apy - supply_apy


def compute_borrow_to_supply_ratio_percent(market: dict[str, Any]) -> float | None:
    total_supply = read_decimal_field_as_optional_decimal(market, "totalSupplyAssets")
    total_borrow = read_decimal_field_as_optional_decimal(market, "totalBorrowAssets")
    if total_supply is None or total_borrow is None:
        return None
    return ratio_to_percent(total_borrow, total_supply)


def read_gas_numeric_field(row: dict[str, Any], field_name: str) -> float | None:
    gas = row.get("gas")
    if gas is None:
        return None
    if not isinstance(gas, dict):
        raise ValueError("Expected 'gas' to be an object or null in dataset rows")

    value = gas.get(field_name)
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    raise ValueError(f"Expected gas field '{field_name}' to be int, float, or null")


def read_gas_decimal_gwei_field(row: dict[str, Any], field_name: str) -> float | None:
    gas = row.get("gas")
    if gas is None:
        return None
    if not isinstance(gas, dict):
        raise ValueError("Expected 'gas' to be an object or null in dataset rows")

    value = gas.get(field_name)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Expected gas field '{field_name}' to be string or null")
    try:
        return float(Decimal(value) / Decimal("1e9"))
    except InvalidOperation as error:
        raise ValueError(f"Invalid decimal gas value for '{field_name}': {value}") from error


def sum_market_field(row_markets: dict[str, dict[str, Any]], field_name: str) -> float | None:
    total = Decimal("0")
    found = False
    for market_id in MARKET_NAMES:
        market = row_markets.get(market_id)
        if market is None:
            continue
        decimal_value = read_decimal_field_as_optional_decimal(market, field_name)
        if decimal_value is None:
            continue
        total += decimal_value
        found = True
    if not found:
        return None
    return float(total)


def sum_market_field_usdc(row_markets: dict[str, dict[str, Any]], field_name: str) -> float | None:
    total = Decimal("0")
    found = False
    for market_id in MARKET_NAMES:
        market = row_markets.get(market_id)
        if market is None:
            continue
        decimal_value = read_decimal_field_as_optional_decimal(market, field_name)
        if decimal_value is None:
            continue
        total += decimal_value
        found = True
    if not found:
        return None
    return float(total / USDC_BASE_UNITS)


if __name__ == "__main__":
    main()
