import { MORPHO_CHAIN_ID } from "./marketIds.js";
import type { MarketHistoryInterval } from "./morphoGraphqlClient.js";
import {
  HISTORICAL_FIELDS,
  type HistoricalPoint,
  type HistoricalSeriesByField,
} from "./normalizeHistoricalData.js";

export interface WindowConfig {
  startTimestamp: number;
  endTimestamp: number;
  interval: MarketHistoryInterval;
}

export interface MarketDatasetRow {
  supplyApyBips: number | null;
  borrowApyBips: number | null;
  utilizationBips: number | null;
  totalSupplyAssets: string | null;
  totalBorrowAssets: string | null;
}

export interface GasSnapshot {
  blockNumber: number | null;
  baseFeePerGasWei: string | null;
  priorityFeePerGasWeiP50: string | null;
  gasPriceWeiP50: string | null;
  gasPriceGweiP50: number | null;
}

export interface DatasetTimestampRow {
  timestamp: number;
  markets: Record<string, MarketDatasetRow>;
  gas: GasSnapshot | null;
}

export interface HistoricalDataset {
  chainId: number;
  window: WindowConfig;
  rows: DatasetTimestampRow[];
}

export interface AlignedMarketRow {
  timestamp: number;
  supplyApy: string | null;
  borrowApy: string | null;
  utilization: string | null;
  totalSupplyAssets: string | null;
  totalBorrowAssets: string | null;
}

export function buildHistoricalDataset(
  markets: Record<string, HistoricalSeriesByField>,
  window: WindowConfig,
  gasByTimestamp: Map<number, GasSnapshot> = new Map(),
): HistoricalDataset {
  const timestamps = collectUnionTimestamps(markets);
  const marketIndexes = Object.fromEntries(
    Object.entries(markets).map(([marketId, seriesByField]) => [marketId, buildValueIndexes(seriesByField)]),
  );

  const rows = timestamps.map((timestamp) => ({
    timestamp,
    markets: Object.fromEntries(
      Object.entries(marketIndexes).map(([marketId, valueIndexes]) => [
        marketId,
        buildMarketDatasetRow(valueIndexes, timestamp),
      ]),
    ),
    gas: gasByTimestamp.get(timestamp) ?? null,
  }));

  return {
    chainId: MORPHO_CHAIN_ID,
    window,
    rows,
  };
}

export function convertMarketTimeseriesToRows(
  seriesByField: HistoricalSeriesByField,
): AlignedMarketRow[] {
  const timestamps = collectUnionTimestamps({ market: seriesByField });
  const valueIndexes = buildValueIndexes(seriesByField);

  return timestamps.map((timestamp) => ({
    timestamp,
    supplyApy: getPointValue(valueIndexes.supplyApy, timestamp),
    borrowApy: getPointValue(valueIndexes.borrowApy, timestamp),
    utilization: getPointValue(valueIndexes.utilization, timestamp),
    totalSupplyAssets: getPointValue(valueIndexes.supplyAssets, timestamp),
    totalBorrowAssets: getPointValue(valueIndexes.borrowAssets, timestamp),
  }));
}

function collectUnionTimestamps(markets: Record<string, HistoricalSeriesByField>): number[] {
  const timestamps = new Set<number>();

  for (const seriesByField of Object.values(markets)) {
    for (const field of HISTORICAL_FIELDS) {
      for (const point of seriesByField[field]) {
        timestamps.add(toSafeNumber(point.x, `timestamp for ${field}`));
      }
    }
  }

  return [...timestamps].sort((left, right) => left - right);
}

function buildMarketDatasetRow(
  valueIndexes: Record<keyof HistoricalSeriesByField, Map<number, string | null>>,
  timestamp: number,
): MarketDatasetRow {
  return {
    supplyApyBips: toBips(getPointValue(valueIndexes.supplyApy, timestamp)),
    borrowApyBips: toBips(getPointValue(valueIndexes.borrowApy, timestamp)),
    utilizationBips: toBips(getPointValue(valueIndexes.utilization, timestamp)),
    totalSupplyAssets: getPointValue(valueIndexes.supplyAssets, timestamp),
    totalBorrowAssets: getPointValue(valueIndexes.borrowAssets, timestamp),
  };
}

function buildValueIndexes(
  seriesByField: HistoricalSeriesByField,
): Record<keyof HistoricalSeriesByField, Map<number, string | null>> {
  return {
    supplyApy: buildValueIndex(seriesByField.supplyApy),
    borrowApy: buildValueIndex(seriesByField.borrowApy),
    utilization: buildValueIndex(seriesByField.utilization),
    supplyAssets: buildValueIndex(seriesByField.supplyAssets),
    borrowAssets: buildValueIndex(seriesByField.borrowAssets),
  };
}

function buildValueIndex(series: HistoricalPoint[]): Map<number, string | null> {
  const index = new Map<number, string | null>();

  for (const point of series) {
    index.set(toSafeNumber(point.x, "series timestamp"), point.y);
  }

  return index;
}

function getPointValue(index: Map<number, string | null>, timestamp: number): string | null {
  return index.get(timestamp) ?? null;
}

function toBips(value: string | null): number | null {
  if (value == null) {
    return null;
  }

  return Math.round(toSafeNumber(value, "basis points input") * 10_000);
}

function toSafeNumber(value: number | string, label: string): number {
  const numericValue = Number(value);

  if (!Number.isFinite(numericValue)) {
    throw new Error(`Invalid numeric value for ${label}: ${String(value)}`);
  }

  return numericValue;
}