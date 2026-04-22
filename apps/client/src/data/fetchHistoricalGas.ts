import { readFile, writeFile } from "node:fs/promises";

import type { GasSnapshot, WindowConfig } from "./buildHistoricalDataset.js";
import { MORPHO_CHAIN_ID } from "./marketIds.js";
import type { MarketHistoryInterval } from "./morphoGraphqlClient.js";

const BASE_PUBLIC_RPC_URL = "https://mainnet.base.org";
const VERBOSE_RPC_LOGS = process.env.VERBOSE_RPC_LOGS === "1";

// Base tends to be around ~2s blocks. We use this only as a search estimate.
const ESTIMATED_BLOCK_TIME_SECONDS = 2;
const INITIAL_LOCAL_SEARCH_WINDOW_BLOCKS = 4_000;
const MAX_LOCAL_SEARCH_WINDOW_BLOCKS = 250_000;

const logger = {
  info(message: string): void {
    console.info(`[${formatLogTimestamp()}] INFO ${message}`);
  },
  debug(message: string): void {
    if (!VERBOSE_RPC_LOGS) {
      return;
    }

    console.debug(`[${formatLogTimestamp()}] DEBUG ${message}`);
  },
  warn(message: string): void {
    console.warn(`[${formatLogTimestamp()}] WARN ${message}`);
  },
  error(message: string): void {
    console.error(`[${formatLogTimestamp()}] ERROR ${message}`);
  },
};

interface JsonRpcSuccess<T> {
  jsonrpc: string;
  id: number;
  result: T;
}

interface JsonRpcError {
  jsonrpc: string;
  id: number;
  error: {
    code: number;
    message: string;
  };
}

interface RpcBlock {
  number: string;
  timestamp: string;
  baseFeePerGas?: string | null;
}

interface FeeHistoryResult {
  baseFeePerGas?: string[] | null;
  reward?: string[][] | null;
}

interface SearchAnchor {
  blockNumber: number;
  timestamp: number;
}

export interface GasHistoryRow {
  timestamp: number;
  gas: GasSnapshot | null;
}

export interface GasHistoryFile {
  chainId: number;
  window: WindowConfig;
  rows: GasHistoryRow[];
}

export async function buildGasSnapshotsForWindow(
  window: WindowConfig,
): Promise<Map<number, GasSnapshot>> {
  const startedAt = Date.now();
  const rpcClient = new RpcClient();
  const timestamps = buildIntervalTimestamps(window);
  const gasByTimestamp = new Map<number, GasSnapshot>();
  const gasByBlockNumber = new Map<number, GasSnapshot>();

  logger.info(
    `[gas-window] start rpc=${BASE_PUBLIC_RPC_URL} window=${formatUnixTimestamp(window.startTimestamp)}..${formatUnixTimestamp(window.endTimestamp)} interval=${window.interval} timestamps=${timestamps.length}`,
  );

  const latestBlockNumber = await getLatestBlockNumber(rpcClient);

  let searchLow = 0;
  let anchor: SearchAnchor | null = null;
  let freshRpcCount = 0;
  let freshRpcElapsedMs = 0;

  for (const [index, timestamp] of timestamps.entries()) {
    const blockNumber = await findNearestBlockNumberByTimestamp(
      rpcClient,
      latestBlockNumber,
      timestamp,
      {
        lowHint: searchLow,
        anchor,
      },
    );

    const resolvedTimestamp = await rpcClient.getBlockTimestamp(blockNumber);
    anchor = {
      blockNumber,
      timestamp: resolvedTimestamp,
    };

    let gasSnapshot = gasByBlockNumber.get(blockNumber);
    const gasSource = gasSnapshot ? "cache" : "fresh-rpc";

    if (!gasSnapshot) {
      const itemStartedAt = Date.now();
      gasSnapshot = await getGasSnapshotForBlock(rpcClient, blockNumber);
      gasByBlockNumber.set(blockNumber, gasSnapshot);
      freshRpcCount += 1;
      freshRpcElapsedMs += Date.now() - itemStartedAt;
    }

    gasByTimestamp.set(timestamp, gasSnapshot);
    searchLow = blockNumber;

    if (shouldLogProgress(index, timestamps.length, 10)) {
      const processed = index + 1;
      const percent = timestamps.length === 0 ? 100 : (processed / timestamps.length) * 100;
      const remaining = timestamps.length - processed;
      const etaMs =
        freshRpcCount > 0 ? (freshRpcElapsedMs / freshRpcCount) * remaining : null;

      logger.info(
        `[gas-window] progress ${processed}/${timestamps.length} (${percent.toFixed(1)}%) target=${formatUnixTimestamp(timestamp)} block=${blockNumber} source=${gasSource} eta=${etaMs == null ? "warming-up" : formatDurationMs(etaMs)}`,
      );
    }
  }

  logger.info(`[gas-window] done duration=${formatDurationMs(Date.now() - startedAt)}`);
  return gasByTimestamp;
}

export async function buildAndPersistGasHistory(
  window: WindowConfig,
  outputPath: string,
): Promise<void> {
  const startedAt = Date.now();
  const rpcClient = new RpcClient();
  const timestamps = buildIntervalTimestamps(window);
  const rowsByTimestamp = new Map<number, GasSnapshot | null>();

  logger.info(
    `[gas-persist] start rpc=${BASE_PUBLIC_RPC_URL} window=${formatUnixTimestamp(window.startTimestamp)}..${formatUnixTimestamp(window.endTimestamp)} interval=${window.interval} timestamps=${timestamps.length} output=${outputPath}`,
  );

  try {
    const existing = await loadGasHistory(outputPath);
    for (const [timestamp, gas] of existing) {
      rowsByTimestamp.set(timestamp, gas);
    }
  } catch (error) {
    const code =
      typeof error === "object" &&
      error !== null &&
      "code" in error &&
      typeof (error as { code?: unknown }).code === "string"
        ? (error as { code: string }).code
        : null;

    if (code === "ENOENT") {
      logger.debug(`[gas-persist] no existing gas artifact at ${outputPath}`);
    } else {
      throw error;
    }
  }

  const latestBlockNumber = await getLatestBlockNumber(rpcClient);
  const gasByBlockNumber = new Map<number, GasSnapshot>();

  let searchLow = 0;
  let anchor: SearchAnchor | null = null;
  let freshRpcCount = 0;
  let freshRpcElapsedMs = 0;

  for (const [index, timestamp] of timestamps.entries()) {
    let blockNumber: number | null = null;
    let gasSource = "artifact-cache";

    if (rowsByTimestamp.has(timestamp)) {
      const existingGas = rowsByTimestamp.get(timestamp);
      if (existingGas?.blockNumber != null) {
        blockNumber = existingGas.blockNumber;
        searchLow = existingGas.blockNumber;

        const blockTimestamp = await rpcClient.getBlockTimestamp(existingGas.blockNumber);
        anchor = {
          blockNumber: existingGas.blockNumber,
          timestamp: blockTimestamp,
        };
      }
    } else {
      blockNumber = await findNearestBlockNumberByTimestamp(
        rpcClient,
        latestBlockNumber,
        timestamp,
        {
          lowHint: searchLow,
          anchor,
        },
      );

      const resolvedTimestamp = await rpcClient.getBlockTimestamp(blockNumber);
      anchor = {
        blockNumber,
        timestamp: resolvedTimestamp,
      };

      let gasSnapshot = gasByBlockNumber.get(blockNumber);
      gasSource = gasSnapshot ? "cache" : "fresh-rpc";

      if (!gasSnapshot) {
        const itemStartedAt = Date.now();
        gasSnapshot = await getGasSnapshotForBlock(rpcClient, blockNumber);
        gasByBlockNumber.set(blockNumber, gasSnapshot);
        freshRpcCount += 1;
        freshRpcElapsedMs += Date.now() - itemStartedAt;
      }

      rowsByTimestamp.set(timestamp, gasSnapshot);
      searchLow = blockNumber;

      const payload: GasHistoryFile = {
        chainId: MORPHO_CHAIN_ID,
        window,
        rows: timestamps.map((ts) => ({
          timestamp: ts,
          gas: rowsByTimestamp.get(ts) ?? null,
        })),
      };

      await writeFile(outputPath, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
    }

    if (shouldLogProgress(index, timestamps.length, 10)) {
      const processed = index + 1;
      const percent = timestamps.length === 0 ? 100 : (processed / timestamps.length) * 100;
      const remaining = timestamps.length - processed;
      const etaMs =
        freshRpcCount > 0 ? (freshRpcElapsedMs / freshRpcCount) * remaining : null;

      logger.info(
        `[gas-persist] progress ${processed}/${timestamps.length} (${percent.toFixed(1)}%) target=${formatUnixTimestamp(timestamp)} block=${blockNumber ?? "n/a"} source=${gasSource} eta=${etaMs == null ? "warming-up" : formatDurationMs(etaMs)}`,
      );
    }
  }

  logger.info(
    `[gas-persist] done output=${outputPath} duration=${formatDurationMs(Date.now() - startedAt)}`,
  );
}

export async function loadGasHistory(path: string): Promise<Map<number, GasSnapshot>> {
  const raw = await readFile(path, "utf8");
  const parsed = JSON.parse(raw) as GasHistoryFile;

  return new Map(
    (parsed.rows ?? [])
      .filter((row): row is GasHistoryRow & { gas: GasSnapshot } => row.gas != null)
      .map((row) => [row.timestamp, row.gas] satisfies [number, GasSnapshot]),
  );
}

export function buildIntervalTimestamps(window: WindowConfig): number[] {
  const timestamps: number[] = [];
  let currentTimestamp = alignTimestampToInterval(window.startTimestamp, window.interval);

  if (currentTimestamp < window.startTimestamp) {
    currentTimestamp = addIntervalSeconds(currentTimestamp, window.interval);
  }

  while (currentTimestamp <= window.endTimestamp) {
    timestamps.push(currentTimestamp);
    currentTimestamp = addIntervalSeconds(currentTimestamp, window.interval);
  }

  return timestamps;
}

export function intervalToSeconds(interval: MarketHistoryInterval): number | null {
  switch (interval) {
    case "HOUR":
      return 60 * 60;
    case "DAY":
      return 24 * 60 * 60;
    case "WEEK":
      return 7 * 24 * 60 * 60;
    case "MONTH":
    case "QUARTER":
    case "YEAR":
      return null;
  }
}

export function alignTimestampToInterval(
  timestamp: number,
  interval: MarketHistoryInterval,
): number {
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
      const weekdayOffset = (date.getUTCDay() + 6) % 7;
      date.setUTCDate(date.getUTCDate() - weekdayOffset);
      break;
    }
    case "MONTH":
      date.setUTCDate(1);
      date.setUTCHours(0, 0, 0, 0);
      break;
    case "QUARTER":
      date.setUTCMonth(Math.floor(date.getUTCMonth() / 3) * 3, 1);
      date.setUTCHours(0, 0, 0, 0);
      break;
    case "YEAR":
      date.setUTCMonth(0, 1);
      date.setUTCHours(0, 0, 0, 0);
      break;
  }

  return Math.floor(date.getTime() / 1000);
}

export async function getLatestBlockNumber(rpcClient: RpcClient): Promise<number> {
  const blockNumberHex = await rpcClient.request<string>("eth_blockNumber", []);
  return hexToNumber(blockNumberHex);
}

export async function getBlockTimestamp(
  rpcClient: RpcClient,
  blockNumber: number,
): Promise<number> {
  return rpcClient.getBlockTimestamp(blockNumber);
}

export async function getGasSnapshotForBlock(
  rpcClient: RpcClient,
  blockNumber: number,
): Promise<GasSnapshot> {
  const block = await rpcClient.getBlock(blockNumber);
  const feeHistory = await rpcClient.request<FeeHistoryResult>("eth_feeHistory", [
    numberToHex(1),
    numberToHex(blockNumber),
    [50],
  ]);

  const baseFeePerGasWeiHex = feeHistory.baseFeePerGas?.[0] ?? block.baseFeePerGas ?? null;
  const priorityFeePerGasWeiHex = feeHistory.reward?.[0]?.[0] ?? null;
  const baseFeePerGasWei = hexToDecimalString(baseFeePerGasWeiHex);
  const priorityFeePerGasWeiP50 = hexToDecimalString(priorityFeePerGasWeiHex);
  const gasPriceWeiP50 =
    baseFeePerGasWei != null && priorityFeePerGasWeiP50 != null
      ? (BigInt(baseFeePerGasWei) + BigInt(priorityFeePerGasWeiP50)).toString()
      : null;

  return {
    blockNumber,
    baseFeePerGasWei,
    priorityFeePerGasWeiP50,
    gasPriceWeiP50,
    gasPriceGweiP50: gasPriceWeiP50 == null ? null : Number(gasPriceWeiP50) / 1e9,
  };
}

async function findNearestBlockNumberByTimestamp(
  rpcClient: RpcClient,
  latestBlockNumber: number,
  targetTimestamp: number,
  options?: {
    lowHint?: number;
    anchor?: SearchAnchor | null;
  },
): Promise<number> {
  const lowHint = Math.max(0, options?.lowHint ?? 0);
  const anchor = options?.anchor ?? null;

  logger.debug(
    `[block-search] start target=${formatUnixTimestamp(targetTimestamp)} lowHint=${lowHint} latestBlock=${latestBlockNumber} anchor=${anchor == null ? "none" : `${anchor.blockNumber}@${formatUnixTimestamp(anchor.timestamp)}`}`,
  );

  const latestTimestamp = await rpcClient.getBlockTimestamp(latestBlockNumber);

  if (targetTimestamp >= latestTimestamp) {
    logger.debug(
      `[block-search] selected block=${latestBlockNumber} latestTimestamp=${formatUnixTimestamp(latestTimestamp)} reason=target-at-or-after-latest`,
    );
    return latestBlockNumber;
  }

  // Fast path: use previous resolved point to estimate the next block and search locally.
  if (anchor != null && targetTimestamp >= anchor.timestamp) {
    const selected = await findNearestBlockNumberByTimestampNearAnchor(
      rpcClient,
      latestBlockNumber,
      targetTimestamp,
      lowHint,
      anchor,
    );

    if (selected != null) {
      return selected;
    }

    logger.debug("[block-search] local search failed to bracket target; falling back to wide search");
  }

  // Fallback: full-range search.
  return await binarySearchNearestBlockNumber(
    rpcClient,
    targetTimestamp,
    lowHint,
    latestBlockNumber,
    lowHint,
    latestBlockNumber,
  );
}

async function findNearestBlockNumberByTimestampNearAnchor(
  rpcClient: RpcClient,
  latestBlockNumber: number,
  targetTimestamp: number,
  lowHint: number,
  anchor: SearchAnchor,
): Promise<number | null> {
  const deltaSeconds = targetTimestamp - anchor.timestamp;
  const estimatedDeltaBlocks = Math.max(
    1,
    Math.round(deltaSeconds / ESTIMATED_BLOCK_TIME_SECONDS),
  );
  const estimatedBlockNumber = clamp(
    anchor.blockNumber + estimatedDeltaBlocks,
    lowHint,
    latestBlockNumber,
  );

  let windowSize = INITIAL_LOCAL_SEARCH_WINDOW_BLOCKS;

  while (windowSize <= MAX_LOCAL_SEARCH_WINDOW_BLOCKS) {
    const low = clamp(estimatedBlockNumber - windowSize, lowHint, latestBlockNumber);
    const high = clamp(estimatedBlockNumber + windowSize, low, latestBlockNumber);

    const lowTimestamp = await rpcClient.getBlockTimestamp(low);
    const highTimestamp = await rpcClient.getBlockTimestamp(high);

    logger.debug(
      `[block-search] local-window low=${low}@${formatUnixTimestamp(lowTimestamp)} estimate=${estimatedBlockNumber} high=${high}@${formatUnixTimestamp(highTimestamp)} window=${windowSize}`,
    );

    if (lowTimestamp <= targetTimestamp && targetTimestamp <= highTimestamp) {
      return await binarySearchNearestBlockNumber(
        rpcClient,
        targetTimestamp,
        low,
        high,
        lowHint,
        latestBlockNumber,
      );
    }

    if (high === latestBlockNumber && highTimestamp < targetTimestamp) {
      return latestBlockNumber;
    }

    windowSize *= 2;
  }

  return null;
}

async function binarySearchNearestBlockNumber(
  rpcClient: RpcClient,
  targetTimestamp: number,
  low: number,
  high: number,
  lowHint: number,
  latestBlockNumber: number,
): Promise<number> {
  let searchLow = low;
  let searchHigh = high;

  while (searchLow <= searchHigh) {
    const mid = Math.floor((searchLow + searchHigh) / 2);
    const midTimestamp = await rpcClient.getBlockTimestamp(mid);

    logger.debug(
      `[block-search] step low=${searchLow} mid=${mid} high=${searchHigh} midTimestamp=${formatUnixTimestamp(midTimestamp)}`,
    );

    if (midTimestamp === targetTimestamp) {
      logger.debug(
        `[block-search] exact-match block=${mid} timestamp=${formatUnixTimestamp(midTimestamp)}`,
      );
      return mid;
    }

    if (midTimestamp < targetTimestamp) {
      searchLow = mid + 1;
    } else {
      searchHigh = mid - 1;
    }
  }

  const leftBlockNumber = clamp(searchHigh, lowHint, latestBlockNumber);
  const rightBlockNumber = clamp(searchLow, lowHint, latestBlockNumber);
  const leftTimestamp = await rpcClient.getBlockTimestamp(leftBlockNumber);
  const rightTimestamp = await rpcClient.getBlockTimestamp(rightBlockNumber);

  const selectedBlockNumber =
    Math.abs(targetTimestamp - leftTimestamp) <= Math.abs(rightTimestamp - targetTimestamp)
      ? leftBlockNumber
      : rightBlockNumber;

  logger.debug(
    `[block-search] selected block=${selectedBlockNumber} left=${leftBlockNumber}@${formatUnixTimestamp(leftTimestamp)} right=${rightBlockNumber}@${formatUnixTimestamp(rightTimestamp)}`,
  );

  return selectedBlockNumber;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function addIntervalSeconds(timestamp: number, interval: MarketHistoryInterval): number {
  const fixedIntervalSeconds = intervalToSeconds(interval);
  if (fixedIntervalSeconds != null) {
    return timestamp + fixedIntervalSeconds;
  }

  const date = new Date(timestamp * 1000);

  switch (interval) {
    case "MONTH":
      date.setUTCMonth(date.getUTCMonth() + 1);
      break;
    case "QUARTER":
      date.setUTCMonth(date.getUTCMonth() + 3);
      break;
    case "YEAR":
      date.setUTCFullYear(date.getUTCFullYear() + 1);
      break;
    case "HOUR":
    case "DAY":
    case "WEEK":
      break;
  }

  return Math.floor(date.getTime() / 1000);
}

function hexToNumber(value: string): number {
  return Number(BigInt(value));
}

function hexToDecimalString(value: string | null | undefined): string | null {
  if (value == null) {
    return null;
  }

  return BigInt(value).toString();
}

function numberToHex(value: number): string {
  return `0x${value.toString(16)}`;
}

function formatLogTimestamp(): string {
  return new Date().toISOString();
}

export function formatUnixTimestamp(ts: number): string {
  return new Date(ts * 1000).toISOString();
}

export function formatDurationMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) {
    return "0.0s";
  }

  return `${(ms / 1000).toFixed(1)}s`;
}

export function summarizeRpcParams(method: string, params: unknown[]): string {
  if (method === "eth_getBlockByNumber") {
    const [blockNumberHex, fullTxObjects] = params;
    return `block=${String(blockNumberHex)} fullTx=${String(fullTxObjects)}`;
  }

  if (method === "eth_feeHistory") {
    const [blockCount, newestBlock, percentiles] = params;
    return `blockCount=${String(blockCount)} newestBlock=${String(newestBlock)} percentiles=${shortenJson(percentiles)}`;
  }

  return shortenJson(params);
}

export function shouldLogProgress(index: number, total: number, every: number): boolean {
  if (total <= 0) {
    return false;
  }

  return index === 0 || index === total - 1 || (index + 1) % every === 0;
}

function shortenJson(value: unknown, maxLength = 120): string {
  const serialized = JSON.stringify(value);
  if (serialized == null) {
    return String(value);
  }

  return serialized.length <= maxLength ? serialized : `${serialized.slice(0, maxLength - 3)}...`;
}

export class RpcClient {
  private readonly blockCache = new Map<number, RpcBlock>();
  private readonly blockTimestampCache = new Map<number, number>();
  private nextId = 0;

  async getBlock(blockNumber: number): Promise<RpcBlock> {
    const cachedBlock = this.blockCache.get(blockNumber);
    if (cachedBlock) {
      return cachedBlock;
    }

    const block = await this.request<RpcBlock>("eth_getBlockByNumber", [
      numberToHex(blockNumber),
      false,
    ]);

    this.blockCache.set(blockNumber, block);
    this.blockTimestampCache.set(blockNumber, hexToNumber(block.timestamp));
    return block;
  }

  async getBlockTimestamp(blockNumber: number): Promise<number> {
    const cached = this.blockTimestampCache.get(blockNumber);
    if (cached != null) {
      return cached;
    }

    const block = await this.getBlock(blockNumber);
    const timestamp = hexToNumber(block.timestamp);
    this.blockTimestampCache.set(blockNumber, timestamp);
    return timestamp;
  }

  async request<T>(method: string, params: unknown[]): Promise<T> {
    const id = this.nextId++;
    const startedAt = Date.now();

    logger.debug(
      `[rpc] request method=${method} id=${id} params=${summarizeRpcParams(method, params)}`,
    );

    let response: Response;

    try {
      response = await fetch(BASE_PUBLIC_RPC_URL, {
        method: "POST",
        headers: {
          "content-type": "application/json",
        },
        body: JSON.stringify({
          jsonrpc: "2.0",
          id,
          method,
          params,
        }),
      });
    } catch (error) {
      logger.error(`[rpc] failed method=${method} id=${id} error=${toErrorMessage(error)}`);
      throw error;
    }

    if (!response.ok) {
      logger.error(
        `[rpc] failed method=${method} id=${id} status=${response.status} statusText=${response.statusText}`,
      );
      throw new Error(`RPC request failed for ${method}: ${response.status} ${response.statusText}`);
    }

    const payload = (await response.json()) as JsonRpcSuccess<T> | JsonRpcError;

    if ("error" in payload) {
      logger.error(
        `[rpc] failed method=${method} id=${id} code=${payload.error.code} message=${payload.error.message}`,
      );
      throw new Error(`RPC error for ${method}: ${payload.error.code} ${payload.error.message}`);
    }

    logger.debug(`[rpc] success method=${method} id=${id} elapsedMs=${Date.now() - startedAt}`);
    return payload.result;
  }
}

function toErrorMessage(error: unknown): string {
  if (error instanceof Error) {
    return error.message;
  }

  return String(error);
}