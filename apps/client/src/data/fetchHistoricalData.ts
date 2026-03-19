import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";

import {
  buildHistoricalDataset,
  type GasSnapshot,
  type WindowConfig,
} from "./buildHistoricalDataset.js";
import { MORPHO_CHAIN_ID, MORPHO_MARKET_IDS, type MorphoMarketId } from "./marketIds.js";
import { fetchMarketHistory, type MarketHistoryInterval } from "./morphoGraphqlClient.js";
import {
  normalizeHistoricalData,
  type HistoricalSeriesByField,
  type RawHistoricalSeriesByField,
} from "./normalizeHistoricalData.js";

const DEFAULT_INTERVAL: MarketHistoryInterval = "HOUR";
const DEFAULT_MONTHS = 3;
const HISTORY_OUTPUT_PATH = path.resolve(
  process.cwd(),
  "python/data/raw/morpho_market_history.json",
);
const DATASET_OUTPUT_PATH = path.resolve(
  process.cwd(),
  "python/data/raw/morpho_market_dataset.json",
);
const DEFAULT_BASE_RPC_URL = "https://mainnet.base.org";

interface CliOptions {
  months?: number;
  start?: string;
  end?: string;
  interval: MarketHistoryInterval;
  baseRpcUrl: string;
}

interface PersistedMarketHistory {
  chainId: number;
  window: WindowConfig;
  markets: Record<string, HistoricalSeriesByField>;
}

interface JsonRpcSuccess<T> {
  jsonrpc: "2.0";
  id: number;
  result: T;
}

interface JsonRpcError {
  jsonrpc: "2.0";
  id: number;
  error: {
    code: number;
    message: string;
    data?: unknown;
  };
}

type JsonRpcResponse<T> = JsonRpcSuccess<T> | JsonRpcError;

interface BlockResponse {
  number: string | null;
  timestamp: string;
}

interface FeeHistoryResponse {
  oldestBlock: string;
  baseFeePerGas: string[];
  reward?: string[][];
}

class RpcClient {
  private requestId = 0;

  constructor(private readonly rpcUrl: string) {}

  async call<T>(method: string, params: unknown[]): Promise<T> {
    this.requestId += 1;

    const response = await fetch(this.rpcUrl, {
      method: "POST",
      headers: {
        "content-type": "application/json",
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: this.requestId,
        method,
        params,
      }),
    });

    if (!response.ok) {
      throw new Error(`RPC request failed with status ${response.status} for method ${method}`);
    }

    const payload = (await response.json()) as JsonRpcResponse<T>;

    if ("error" in payload) {
      throw new Error(`RPC error for ${method}: ${payload.error.message}`);
    }

    return payload.result;
  }
}

async function main() {
  const cliOptions = parseCliArgs(process.argv.slice(2));
  const window = resolveWindow(cliOptions);

  const markets = Object.fromEntries(
    await Promise.all(
      MORPHO_MARKET_IDS.map(async (marketId) => {
        console.log(`Fetching historical data for ${marketId}`);
        const historicalData = await fetchMarketHistoricalData(marketId, window);
        return [marketId, historicalData] satisfies [MorphoMarketId, HistoricalSeriesByField];
      }),
    ),
  );

  console.log("Fetching historical Base gas data...");
  const gasByTimestamp = await fetchHistoricalGasByTimestamp(window, cliOptions.baseRpcUrl);

  const payload: PersistedMarketHistory = {
    chainId: MORPHO_CHAIN_ID,
    window,
    markets,
  };

  const dataset = buildHistoricalDataset(markets, window, gasByTimestamp);

  await mkdir(path.dirname(HISTORY_OUTPUT_PATH), { recursive: true });
  await writeFile(HISTORY_OUTPUT_PATH, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  await writeFile(DATASET_OUTPUT_PATH, `${JSON.stringify(dataset, null, 2)}\n`, "utf8");

  console.log(`Historical market data saved to ${HISTORY_OUTPUT_PATH}`);
  console.log(`Historical dataset saved to ${DATASET_OUTPUT_PATH}`);
}

async function fetchMarketHistoricalData(
  marketId: MorphoMarketId,
  window: WindowConfig,
): Promise<HistoricalSeriesByField> {
  const history = await fetchMarketHistory(
    marketId,
    window.startTimestamp,
    window.endTimestamp,
    window.interval,
  );

  const historicalState: RawHistoricalSeriesByField = {
    supplyApy: history.supplyApy,
    borrowApy: history.borrowApy,
    utilization: history.utilization,
    supplyAssets: history.supplyAssets,
    borrowAssets: history.borrowAssets,
  };

  return normalizeHistoricalData(historicalState);
}

async function fetchHistoricalGasByTimestamp(
  window: WindowConfig,
  baseRpcUrl: string,
): Promise<Map<number, GasSnapshot>> {
  const timestamps = buildIntervalTimestamps(window);
  const rpc = new RpcClient(baseRpcUrl);
  const latestBlock = await getLatestBlockNumber(rpc);

  const blockTimestampCache = new Map<number, number>();
  const nearestBlockCache = new Map<number, number>();
  const gasCache = new Map<number, GasSnapshot>();
  const gasByTimestamp = new Map<number, GasSnapshot>();

  const getCachedBlockTimestamp = async (blockNumber: number): Promise<number> => {
    const cached = blockTimestampCache.get(blockNumber);
    if (cached != null) {
      return cached;
    }

    const timestamp = await getBlockTimestamp(rpc, blockNumber);
    blockTimestampCache.set(blockNumber, timestamp);
    return timestamp;
  };

  const findNearestBlockForTimestamp = async (targetTimestamp: number): Promise<number> => {
    const cached = nearestBlockCache.get(targetTimestamp);
    if (cached != null) {
      return cached;
    }

    let low = 0;
    let high = latestBlock;

    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      const midTimestamp = await getCachedBlockTimestamp(mid);

      if (midTimestamp < targetTimestamp) {
        low = mid + 1;
      } else if (midTimestamp > targetTimestamp) {
        high = mid - 1;
      } else {
        nearestBlockCache.set(targetTimestamp, mid);
        return mid;
      }
    }

    const candidates = await Promise.all(
      [...new Set([Math.max(0, high), Math.min(latestBlock, low)])].map(async (blockNumber) => ({
        blockNumber,
        distance: Math.abs((await getCachedBlockTimestamp(blockNumber)) - targetTimestamp),
      })),
    );

    candidates.sort((left, right) => left.distance - right.distance);
    const nearest = candidates[0]?.blockNumber ?? 0;
    nearestBlockCache.set(targetTimestamp, nearest);
    return nearest;
  };

  for (let index = 0; index < timestamps.length; index += 1) {
    const timestamp = timestamps[index];
    if (timestamp == null) {
      continue;
    }

    const nearestBlock = await findNearestBlockForTimestamp(timestamp);

    let gasSnapshot = gasCache.get(nearestBlock);
    if (gasSnapshot == null) {
      gasSnapshot = await getGasSnapshotForBlock(rpc, nearestBlock);
      gasCache.set(nearestBlock, gasSnapshot);
    }

    gasByTimestamp.set(timestamp, gasSnapshot);

    if ((index + 1) % 50 === 0 || index === 0) {
      console.log(`Fetched gas for ${index + 1}/${timestamps.length} timestamps`);
    }
  }

  return gasByTimestamp;
}

function buildIntervalTimestamps(window: WindowConfig): number[] {
  const stepSeconds = intervalToSeconds(window.interval);
  const timestamps: number[] = [];

  let current = alignTimestampToInterval(window.startTimestamp, window.interval);

  while (current <= window.endTimestamp) {
    timestamps.push(current);
    current += stepSeconds;
  }

  return timestamps;
}

function intervalToSeconds(interval: MarketHistoryInterval): number {
  switch (interval) {
    case "HOUR":
      return 60 * 60;
    case "DAY":
      return 24 * 60 * 60;
    case "WEEK":
      return 7 * 24 * 60 * 60;
    case "MONTH":
      return 30 * 24 * 60 * 60;
    case "QUARTER":
      return 90 * 24 * 60 * 60;
    case "YEAR":
      return 365 * 24 * 60 * 60;
    default:
      throw new Error(`Unsupported interval for gas alignment: ${interval satisfies never}`);
  }
}

function alignTimestampToInterval(timestamp: number, interval: MarketHistoryInterval): number {
  const date = new Date(timestamp * 1000);

  switch (interval) {
    case "HOUR":
      date.setUTCMinutes(0, 0, 0);
      break;
    case "DAY":
      date.setUTCHours(0, 0, 0, 0);
      break;
    case "WEEK": {
      date.setUTCHours(0, 0, 0, 0);
      const day = date.getUTCDay();
      const offset = (day + 6) % 7;
      date.setUTCDate(date.getUTCDate() - offset);
      break;
    }
    case "MONTH":
      date.setUTCDate(1);
      date.setUTCHours(0, 0, 0, 0);
      break;
    case "QUARTER": {
      const month = date.getUTCMonth();
      const quarterStartMonth = month - (month % 3);
      date.setUTCMonth(quarterStartMonth, 1);
      date.setUTCHours(0, 0, 0, 0);
      break;
    }
    case "YEAR":
      date.setUTCMonth(0, 1);
      date.setUTCHours(0, 0, 0, 0);
      break;
    default:
      throw new Error(`Unsupported interval alignment: ${interval satisfies never}`);
  }

  return Math.floor(date.getTime() / 1000);
}

async function getLatestBlockNumber(rpc: RpcClient): Promise<number> {
  const result = await rpc.call<string>("eth_blockNumber", []);
  return hexToNumber(result);
}

async function getBlockTimestamp(rpc: RpcClient, blockNumber: number): Promise<number> {
  const block = await rpc.call<BlockResponse | null>("eth_getBlockByNumber", [
    toHex(blockNumber),
    false,
  ]);

  if (block == null) {
    throw new Error(`Block not found: ${blockNumber}`);
  }

  return hexToNumber(block.timestamp);
}

async function getGasSnapshotForBlock(rpc: RpcClient, blockNumber: number): Promise<GasSnapshot> {
  const feeHistory = await rpc.call<FeeHistoryResponse>("eth_feeHistory", [
    toHex(1),
    toHex(blockNumber),
    [50],
  ]);

  const baseFeeHex = feeHistory.baseFeePerGas[0];
  if (baseFeeHex == null) {
    throw new Error(`Missing baseFeePerGas for block ${blockNumber}`);
  }

  const priorityFeeHex = feeHistory.reward?.[0]?.[0] ?? "0x0";

  const baseFeeWei = BigInt(baseFeeHex);
  const priorityFeeWei = BigInt(priorityFeeHex);
  const gasPriceWei = baseFeeWei + priorityFeeWei;

  return {
    blockNumber,
    baseFeePerGasWei: baseFeeWei.toString(),
    priorityFeePerGasWeiP50: priorityFeeWei.toString(),
    gasPriceWeiP50: gasPriceWei.toString(),
    gasPriceGweiP50: Number(gasPriceWei) / 1e9,
  };
}

function toHex(value: number): string {
  return `0x${value.toString(16)}`;
}

function hexToNumber(value: string): number {
  const parsed = Number.parseInt(value, 16);

  if (!Number.isFinite(parsed)) {
    throw new Error(`Invalid hex number: ${value}`);
  }

  return parsed;
}

function parseCliArgs(argv: string[]): CliOptions {
  const options: CliOptions = {
    interval: DEFAULT_INTERVAL,
    baseRpcUrl: process.env.BASE_RPC_URL ?? DEFAULT_BASE_RPC_URL,
  };

  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index];

    if (arg == null || arg === "--") {
      continue;
    }

    const value = argv[index + 1];

    if (!arg.startsWith("--")) {
      throw new Error(`Unexpected argument: ${arg}`);
    }

    if (value == null || value.startsWith("--")) {
      throw new Error(`Missing value for argument: ${arg}`);
    }

    switch (arg) {
      case "--months": {
        const months = Number.parseInt(value, 10);

        if (!Number.isInteger(months) || months <= 0) {
          throw new Error(`Invalid --months value: ${value}`);
        }

        options.months = months;
        break;
      }
      case "--start":
        options.start = value;
        break;
      case "--end":
        options.end = value;
        break;
      case "--interval":
        options.interval = parseInterval(value);
        break;
      case "--base-rpc-url":
        options.baseRpcUrl = value;
        break;
      default:
        throw new Error(`Unknown argument: ${arg}`);
    }

    index += 1;
  }

  return options;
}

function resolveWindow(options: CliOptions): WindowConfig {
  const endDate = options.end ? parseDateInput(options.end) : new Date();
  const startDate = options.start
    ? parseDateInput(options.start)
    : subtractUtcMonths(endDate, options.months ?? DEFAULT_MONTHS);

  const startTimestamp = Math.floor(startDate.getTime() / 1000);
  const endTimestamp = Math.floor(endDate.getTime() / 1000);

  if (startTimestamp >= endTimestamp) {
    throw new Error("The start timestamp must be earlier than the end timestamp");
  }

  return {
    startTimestamp,
    endTimestamp,
    interval: options.interval,
  };
}

function parseInterval(value: string): MarketHistoryInterval {
  const normalizedValue = value.toUpperCase();

  if (
    normalizedValue === "YEAR" ||
    normalizedValue === "QUARTER" ||
    normalizedValue === "MONTH" ||
    normalizedValue === "WEEK" ||
    normalizedValue === "DAY" ||
    normalizedValue === "HOUR"
  ) {
    return normalizedValue;
  }

  throw new Error(
    `Unsupported interval: ${value}. Expected YEAR, QUARTER, MONTH, WEEK, DAY, or HOUR.`,
  );
}

function parseDateInput(value: string): Date {
  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    const date = new Date(`${value}T00:00:00.000Z`);

    if (Number.isNaN(date.getTime())) {
      throw new Error(`Invalid date value: ${value}`);
    }

    return date;
  }

  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,3})?$/.test(value)) {
    const date = new Date(`${value}Z`);

    if (Number.isNaN(date.getTime())) {
      throw new Error(`Invalid date value: ${value}`);
    }

    return date;
  }

  if (/^\d+$/.test(value)) {
    const timestamp = Number.parseInt(value, 10);
    const milliseconds = value.length <= 10 ? timestamp * 1000 : timestamp;
    const date = new Date(milliseconds);

    if (Number.isNaN(date.getTime())) {
      throw new Error(`Invalid timestamp: ${value}`);
    }

    return date;
  }

  const date = new Date(value);

  if (Number.isNaN(date.getTime())) {
    throw new Error(`Invalid date value: ${value}`);
  }

  return date;
}

function subtractUtcMonths(date: Date, months: number): Date {
  const result = new Date(date);
  result.setUTCMonth(result.getUTCMonth() - months);
  return result;
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exit(1);
});