import { mkdir, writeFile } from "node:fs/promises";
import path from "node:path";

import { buildHistoricalDataset, type WindowConfig } from "./buildHistoricalDataset.js";
import { buildHistoricalSnapshots } from "./buildHistoricalSnapshots.js";
import {
  MORPHO_CHAIN_ID,
  MORPHO_DEFAULT_VAULT_ADDRESS,
  MORPHO_MARKET_IDS,
  type MorphoMarketId,
} from "./marketIds.js";
import {
  fetchMarketHistory,
  fetchVaultReallocates,
  fetchVaultV2State,
  type MarketHistoryInterval,
} from "./morphoGraphqlClient.js";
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
const SNAPSHOTS_OUTPUT_PATH = path.resolve(process.cwd(), "python/data/raw/morpho_snapshots.json");

interface CliOptions {
  months?: number;
  start?: string;
  end?: string;
  interval: MarketHistoryInterval;
  vaultAddress?: string;
}

interface PersistedMarketHistory {
  chainId: number;
  window: WindowConfig;
  markets: Record<string, HistoricalSeriesByField>;
}

async function main() {
  const cliOptions = parseCliArgs(process.argv.slice(2));
  const window = resolveWindow(cliOptions);
  const vaultAddress = resolveVaultAddress(cliOptions);

  const markets = Object.fromEntries(
    await Promise.all(
      MORPHO_MARKET_IDS.map(async (marketId) => {
        console.log(`Fetching historical data for ${marketId}`);
        const historicalData = await fetchMarketHistoricalData(marketId, window);
        return [marketId, historicalData] satisfies [MorphoMarketId, HistoricalSeriesByField];
      }),
    ),
  );

  const payload: PersistedMarketHistory = {
    chainId: MORPHO_CHAIN_ID,
    window,
    markets,
  };
  const dataset = buildHistoricalDataset(markets, window);
  const vaultState = await fetchVaultV2State(vaultAddress);
  const allocationHistory = (await fetchVaultReallocates(vaultAddress)).filter((entry) =>
    MORPHO_MARKET_IDS.includes(entry.marketId as MorphoMarketId),
  );
  const snapshots = buildHistoricalSnapshots({
    dataset,
    vaultAddress,
    currentTotalAssets: vaultState.totalAssets,
    currentAllocations: vaultState.marketAllocations,
    allocationHistory,
    assetDecimals: vaultState.assetDecimals,
  });

  await mkdir(path.dirname(HISTORY_OUTPUT_PATH), { recursive: true });
  await writeFile(HISTORY_OUTPUT_PATH, `${JSON.stringify(payload, null, 2)}\n`, "utf8");
  await writeFile(DATASET_OUTPUT_PATH, `${JSON.stringify(dataset, null, 2)}\n`, "utf8");
  await writeFile(SNAPSHOTS_OUTPUT_PATH, `${JSON.stringify(snapshots, null, 2)}\n`, "utf8");

  console.log(`Historical market data saved to ${HISTORY_OUTPUT_PATH}`);
  console.log(`Historical dataset saved to ${DATASET_OUTPUT_PATH}`);
  console.log(`Historical snapshots saved to ${SNAPSHOTS_OUTPUT_PATH}`);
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

function parseCliArgs(argv: string[]): CliOptions {
  const options: CliOptions = {
    interval: DEFAULT_INTERVAL,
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
      case "--vault":
        options.vaultAddress = value;
        break;
      default:
        throw new Error(`Unknown argument: ${arg}`);
    }

    index += 1;
  }

  return options;
}

function resolveVaultAddress(options: CliOptions): string {
  const vaultAddress = options.vaultAddress ?? MORPHO_DEFAULT_VAULT_ADDRESS;

  if (!vaultAddress) {
    throw new Error(
      "Missing vault address. Pass --vault or set VAULT_WHITELIST_8453 in the environment.",
    );
  }

  return vaultAddress;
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
