import fs from "node:fs";
import path from "node:path";

import {
  decodeAbiParameters,
  parseAbiParameters,
  type Hex,
} from "viem";

import type { Strategy } from "../strategies/strategy";
import type { VaultV2Data, Reallocation, ReallocationAction } from "../utils/types";

// -----------------------------
// Config
// -----------------------------

const BIPS_DENOMINATOR = 10_000;
const HOURS_PER_YEAR = 24 * 365;

// You can tune this to something closer to your real execution.
// Base is cheap, so start conservative.
const DEFAULT_GAS_UNITS_PER_REALLOCATION = 350_000n;

// If your vault token is USDC-like with 6 decimals, use 1e6.
// Adjust if your accounting uses something else.
const ASSET_DECIMALS = 1_000_000n;

// -----------------------------
// Dataset types
// -----------------------------

type DatasetRow = {
  timestamp: number;
  markets: Record<
    string,
    {
      supplyApyBips: number | null;
      borrowApyBips: number | null;
      utilizationBips: number | null;
      totalSupplyAssets: string | null;
      totalBorrowAssets: string | null;
    }
  >;
  gas:
    | {
        blockNumber: number | null;
        baseFeePerGasWei: string | null;
        priorityFeePerGasWeiP50: string | null;
        gasPriceWeiP50: string | null;
        gasPriceGweiP50: number | null;
      }
    | null;
};

type DatasetFile = {
  chainId: number;
  window: {
    startTimestamp: number;
    endTimestamp: number;
    interval: string;
  };
  rows: DatasetRow[];
};

// -----------------------------
// Minimal runtime market/vault types
// -----------------------------

type RuntimeMarket = {
  id: string;
  vaultAssets: bigint;
  caps: { absolute: bigint };
  params: {
    loanToken: string;
    collateralToken: string;
    oracle: string;
    irm: string;
    lltv: bigint;
  };
  state: {
    totalSupplyAssets: bigint;
    totalBorrowAssets: bigint;
    supplyApyBips?: number;
    borrowApyBips?: number;
    utilizationBips?: number;
  };
};

type RuntimeVaultSnapshot = VaultV2Data & {
  timestamp?: number;
  gas?: DatasetRow["gas"];
};

type MarketMeta = {
  id: string;
  loanToken: string;
  collateralToken: string;
  oracle: string;
  irm: string;
  lltv: bigint;
  capAbsolute: bigint;
};

type BacktestConfig = {
  datasetPath: string;
  initialAssets: bigint;
  idleStartBips?: bigint;
  gasUnitsPerReallocation?: bigint;
  adapterAddress: `0x${string}`;
  vaultAddress: `0x${string}`;
  markets: MarketMeta[];
};

type StepResult = {
  timestamp: number;
  totalAssetsBefore: bigint;
  totalAssetsAfterYield: bigint;
  totalAssetsAfterGas: bigint;
  idleAssets: bigint;
  allocatedAssets: bigint;
  grossYieldAssets: bigint;
  gasCostAssets: bigint;
  rebalanced: boolean;
  allocationCount: number;
  deallocationCount: number;
  turnoverAssets: bigint;
  weightsBips: Record<string, number>;
};

type BacktestSummary = {
  startTimestamp: number;
  endTimestamp: number;
  initialAssets: bigint;
  finalAssets: bigint;
  totalReturnPct: number;
  annualizedReturnPct: number;
  totalGasAssets: bigint;
  totalGrossYieldAssets: bigint;
  totalRebalances: number;
  maxDrawdownPct: number;
  history: StepResult[];
};

// -----------------------------
// Helpers
// -----------------------------

function readDataset(datasetPath: string): DatasetFile {
  const raw = fs.readFileSync(path.resolve(datasetPath), "utf8");
  return JSON.parse(raw) as DatasetFile;
}

function bigintSum(values: bigint[]): bigint {
  return values.reduce((a, b) => a + b, 0n);
}

function clampMinBigint(x: bigint, min: bigint): bigint {
  return x < min ? min : x;
}

function toNumberSafe(x: bigint): number {
  return Number(x);
}

function calcHourlyYieldFromApyBips(principal: bigint, apyBips: number): bigint {
  if (principal <= 0n || apyBips <= 0) return 0n;
  return (principal * BigInt(apyBips)) / BigInt(BIPS_DENOMINATOR * HOURS_PER_YEAR);
}

function computeWeightsBips(markets: RuntimeMarket[], idleAssets: bigint, totalAssets: bigint) {
  const out: Record<string, number> = {};
  if (totalAssets <= 0n) return out;

  out["0xidle"] = Number((idleAssets * 10_000n) / totalAssets);
  for (const m of markets) {
    out[m.id.toLowerCase()] = Number((m.vaultAssets * 10_000n) / totalAssets);
  }
  return out;
}

// -----------------------------
// Backtester
// -----------------------------

export class HistoricalBacktester {
  constructor(
    private readonly strategy: Strategy,
    private readonly config: BacktestConfig,
  ) {}

  async run(): Promise<BacktestSummary> {
    const dataset = readDataset(this.config.datasetPath);

    if (!dataset.rows.length) {
      throw new Error("Dataset is empty.");
    }

    const gasUnitsPerReallocation =
      this.config.gasUnitsPerReallocation ?? DEFAULT_GAS_UNITS_PER_REALLOCATION;

    const idleStartBips = this.config.idleStartBips ?? 1_000n;

    const runtimeMarkets: RuntimeMarket[] = this.config.markets.map((m) => ({
      id: m.id.toLowerCase(),
      vaultAssets: 0n,
      caps: { absolute: m.capAbsolute },
      params: {
        loanToken: m.loanToken,
        collateralToken: m.collateralToken,
        oracle: m.oracle,
        irm: m.irm,
        lltv: m.lltv,
      },
      state: {
        totalSupplyAssets: 0n,
        totalBorrowAssets: 0n,
      },
    }));

    let totalAssets = this.config.initialAssets;
    let idleAssets = (totalAssets * idleStartBips) / 10_000n;
    let remaining = totalAssets - idleAssets;

    // initial equal allocation across markets
    for (let i = 0; i < runtimeMarkets.length; i++) {
      const market = runtimeMarkets[i];
      if (!market) continue;

      if (i < runtimeMarkets.length - 1) {
        const alloc = remaining / BigInt(runtimeMarkets.length - i);
        market.vaultAssets = alloc;
        remaining -= alloc;
      } else {
        market.vaultAssets = remaining;
      }
    }

    let cumulativeGas = 0n;
    let cumulativeYield = 0n;
    let totalRebalances = 0;

    const history: StepResult[] = [];

    let runningPeak = totalAssets;
    let maxDrawdownPct = 0;

    for (const row of dataset.rows) {
      this.injectRowStateIntoMarkets(runtimeMarkets, row);

      const totalAssetsBefore = idleAssets + bigintSum(runtimeMarkets.map((m) => m.vaultAssets));

      const snapshot = this.buildVaultSnapshot(
        runtimeMarkets,
        idleAssets,
        totalAssetsBefore,
        row,
      );

      const reallocation = await this.strategy.findReallocation(snapshot);

      let gasCostAssets = 0n;
      let didRebalance = false;
      let allocationCount = 0;
      let deallocationCount = 0;
      let turnoverAssets = 0n;

      if (reallocation) {
        const result = this.applyReallocation(runtimeMarkets, reallocation, idleAssets);

        idleAssets = result.idleAssetsAfter;
        allocationCount = result.allocationCount;
        deallocationCount = result.deallocationCount;
        turnoverAssets = result.turnoverAssets;

        if (allocationCount + deallocationCount > 0) {
          didRebalance = true;
          totalRebalances += 1;

          const gasPriceWei = this.toBigIntSafe(row.gas?.gasPriceWeiP50);
          const totalOps = BigInt(allocationCount + deallocationCount);
          const gasWei = gasUnitsPerReallocation * totalOps * gasPriceWei;

          const ETH_PRICE_USDC_6 = 3_000n * ASSET_DECIMALS;
          gasCostAssets = (gasWei * ETH_PRICE_USDC_6) / 1_000_000_000_000_000_000n;

          idleAssets = clampMinBigint(idleAssets - gasCostAssets, 0n);
          cumulativeGas += gasCostAssets;
        }
      }

      let grossYieldAssets = 0n;

      for (const market of runtimeMarkets) {
        const d = row.markets[market.id];
        const apyBips = this.toNumberSafeField(d?.supplyApyBips);
        const yieldAssets = calcHourlyYieldFromApyBips(market.vaultAssets, apyBips);
        market.vaultAssets += yieldAssets;
        grossYieldAssets += yieldAssets;
      }

      cumulativeYield += grossYieldAssets;

      const totalAssetsAfterYield = idleAssets + bigintSum(runtimeMarkets.map((m) => m.vaultAssets));
      const totalAssetsAfterGas = totalAssetsAfterYield;
      totalAssets = totalAssetsAfterGas;

      if (totalAssets > runningPeak) runningPeak = totalAssets;
      if (runningPeak > 0n) {
        const ddPct =
          (toNumberSafe(runningPeak - totalAssets) / toNumberSafe(runningPeak)) * 100;
        if (ddPct > maxDrawdownPct) maxDrawdownPct = ddPct;
      }

      history.push({
        timestamp: row.timestamp,
        totalAssetsBefore,
        totalAssetsAfterYield,
        totalAssetsAfterGas,
        idleAssets,
        allocatedAssets: bigintSum(runtimeMarkets.map((m) => m.vaultAssets)),
        grossYieldAssets,
        gasCostAssets,
        rebalanced: didRebalance,
        allocationCount,
        deallocationCount,
        turnoverAssets,
        weightsBips: computeWeightsBips(runtimeMarkets, idleAssets, totalAssets),
      });
    }

    const startTimestamp = dataset.rows[0]!.timestamp;
    const endTimestamp = dataset.rows[dataset.rows.length - 1]!.timestamp;
    const hours = Math.max(1, Math.floor((endTimestamp - startTimestamp) / 3600));

    const totalReturnPct =
      (toNumberSafe(totalAssets - this.config.initialAssets) /
        toNumberSafe(this.config.initialAssets)) *
      100;

    const annualizedReturnPct =
      (Math.pow(
        toNumberSafe(totalAssets) / toNumberSafe(this.config.initialAssets),
        HOURS_PER_YEAR / hours,
      ) -
        1) *
      100;

    return {
      startTimestamp,
      endTimestamp,
      initialAssets: this.config.initialAssets,
      finalAssets: totalAssets,
      totalReturnPct,
      annualizedReturnPct,
      totalGasAssets: cumulativeGas,
      totalGrossYieldAssets: cumulativeYield,
      totalRebalances,
      maxDrawdownPct,
      history,
    };
  }

  private injectRowStateIntoMarkets(markets: RuntimeMarket[], row: DatasetRow) {
    for (const market of markets) {
      const d = row.markets[market.id];
      if (!d) continue;

      market.state.totalSupplyAssets = this.toBigIntSafe(d.totalSupplyAssets);
      market.state.totalBorrowAssets = this.toBigIntSafe(d.totalBorrowAssets);
      market.state.supplyApyBips = this.toNumberSafeField(d.supplyApyBips);
      market.state.borrowApyBips = this.toNumberSafeField(d.borrowApyBips);
      market.state.utilizationBips = this.toNumberSafeField(d.utilizationBips);
    }
  }

  private buildVaultSnapshot(
    markets: RuntimeMarket[],
    idleAssets: bigint,
    totalAssets: bigint,
    row: DatasetRow,
  ): RuntimeVaultSnapshot {
    return {
      vaultAddress: this.config.vaultAddress,
      totalAssets,
      idleAssets,
      marketsV1Data: {
        adapterAddress: this.config.adapterAddress,
        markets,
      },
      timestamp: row.timestamp,
      gas: row.gas,
    } as RuntimeVaultSnapshot;
  }

  private applyReallocation(
    markets: RuntimeMarket[],
    reallocation: Reallocation,
    idleAssetsBefore: bigint,
  ) {
    let idleAssets = idleAssetsBefore;
    let turnoverAssets = 0n;

    const resolveMarket = (action: ReallocationAction): RuntimeMarket | undefined => {
      const marketInfo = this.decodeMarketParams(action.data);

      return markets.find((market) => {
        return (
          market.params.loanToken.toLowerCase() === marketInfo.loanToken.toLowerCase() &&
          market.params.collateralToken.toLowerCase() === marketInfo.collateralToken.toLowerCase() &&
          market.params.oracle.toLowerCase() === marketInfo.oracle.toLowerCase() &&
          market.params.irm.toLowerCase() === marketInfo.irm.toLowerCase() &&
          market.params.lltv === marketInfo.lltv
        );
      });
    };

    for (const deallocation of reallocation.deallocations) {
      const market = resolveMarket(deallocation);
      if (!market) continue;

      const amount =
        deallocation.assets > market.vaultAssets ? market.vaultAssets : deallocation.assets;

      market.vaultAssets -= amount;
      idleAssets += amount;
      turnoverAssets += amount;
    }

    for (const allocation of reallocation.allocations) {
      const market = resolveMarket(allocation);
      if (!market) continue;

      const amount = allocation.assets > idleAssets ? idleAssets : allocation.assets;

      market.vaultAssets += amount;
      idleAssets -= amount;
      turnoverAssets += amount;
    }

    return {
      idleAssetsAfter: idleAssets,
      allocationCount: reallocation.allocations.length,
      deallocationCount: reallocation.deallocations.length,
      turnoverAssets,
    };
  }

  private decodeMarketParams(data: Hex) {
    const decoded = decodeAbiParameters(
      parseAbiParameters("address,address,address,address,uint256"),
      data,
    );

    const [loanToken, collateralToken, oracle, irm, lltv] = decoded;

    return {
      loanToken,
      collateralToken,
      oracle,
      irm,
      lltv,
    };
  }

  private toBigIntSafe(value: string | number | bigint | null | undefined): bigint {
    if (value === null || value === undefined) return 0n;
    if (typeof value === "bigint") return value;
    if (typeof value === "number") {
      if (!Number.isFinite(value)) return 0n;
      return BigInt(Math.floor(value));
    }
    if (typeof value === "string") {
      const trimmed = value.trim();
      if (trimmed === "" || trimmed.toLowerCase() === "null") return 0n;
      return BigInt(trimmed);
    }
    return 0n;
  }

  private toNumberSafeField(value: number | string | null | undefined): number {
    if (value === null || value === undefined) return 0;
    if (typeof value === "number") return Number.isFinite(value) ? value : 0;
    if (typeof value === "string") {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : 0;
    }
    return 0;
  }
}