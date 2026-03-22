// src/rl/env.ts

import fs from "node:fs";
import path from "node:path";

const BIPS_DENOMINATOR = 10_000;
const HOURS_PER_YEAR = 24 * 365;
const DEFAULT_GAS_UNITS_PER_REALLOCATION = 350_000n;
const ASSET_DECIMALS = 1_000_000n;

export type DatasetRow = {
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

export type DatasetFile = {
  chainId: number;
  window: {
    startTimestamp: number;
    endTimestamp: number;
    interval: string;
  };
  rows: DatasetRow[];
};

export type MarketMeta = {
  id: string;
  loanToken: string;
  collateralToken: string;
  oracle: string;
  irm: string;
  lltv: bigint;
  capAbsolute: bigint;
};

export type RuntimeMarket = {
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

export type RlMarketObservation = {
  marketId: string;
  supplyApyBips: number;
  borrowApyBips: number;
  utilizationBips: number;
  totalSupplyAssets: number;
  totalBorrowAssets: number;
  currentWeightBips: number;
};

export type RlState = {
  timestamp: number;
  markets: RlMarketObservation[];
  vault: {
    totalAssets: number;
    idleAssets: number;
    idleWeightBips: number;
    gasPriceWei: number;
    lastTurnoverAssets: number;
    lastTurnoverBips: number;
  };
};

export type RlAction = {
  targetWeightBips: Record<string, number>;
};

export type StepInfo = {
  grossYieldAssets: bigint;
  gasCostAssets: bigint;
  turnoverAssets: bigint;
  turnoverBips: number;
  rebalanced: boolean;
  totalAssetsBefore: bigint;
  totalAssetsAfter: bigint;
  idleAssetsAfter: bigint;
  weightsBips: Record<string, number>;
};

export type EnvStepResult = {
  state: RlState;
  reward: number;
  done: boolean;
  info: StepInfo;
};

export type RlEnvConfig = {
  datasetPath: string;
  initialAssets: bigint;
  idleStartBips?: bigint;
  gasUnitsPerReallocation?: bigint;
  turnoverPenaltyCoeff?: number;
  gasPenaltyCoeff?: number;
  marketIds: string[];
  markets: MarketMeta[];
};

export interface AllocationPolicy {
  decide(state: RlState): RlAction;
}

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

function calcHourlyYieldFromApyBips(principal: bigint, apyBips: number): bigint {
  if (principal <= 0n || apyBips <= 0) return 0n;
  return (principal * BigInt(apyBips)) / BigInt(BIPS_DENOMINATOR * HOURS_PER_YEAR);
}

function computeWeightsBips(
  markets: RuntimeMarket[],
  idleAssets: bigint,
  totalAssets: bigint,
): Record<string, number> {
  const out: Record<string, number> = {};
  if (totalAssets <= 0n) return out;

  out["0xidle"] = Number((idleAssets * 10_000n) / totalAssets);
  for (const m of markets) {
    out[m.id.toLowerCase()] = Number((m.vaultAssets * 10_000n) / totalAssets);
  }
  return out;
}

export class LendingVaultEnv {
  private readonly dataset: DatasetFile;
  private readonly gasUnitsPerReallocation: bigint;
  private readonly idleStartBips: bigint;

  private runtimeMarkets: RuntimeMarket[] = [];
  private idleAssets = 0n;
  private totalAssets = 0n;
  private rowIndex = 0;

  private lastTurnoverAssets = 0n;
  private lastTurnoverBips = 0;
  private lastRebalanceTimestamp: number | null = null;

  constructor(private readonly config: RlEnvConfig) {
    this.dataset = readDataset(config.datasetPath);
    if (!this.dataset.rows.length) {
      throw new Error("Dataset is empty.");
    }

    this.gasUnitsPerReallocation =
      config.gasUnitsPerReallocation ?? DEFAULT_GAS_UNITS_PER_REALLOCATION;

    this.idleStartBips = config.idleStartBips ?? 1_000n;
  }

  reset(): RlState {
    this.rowIndex = 0;
    this.lastTurnoverAssets = 0n;
    this.lastTurnoverBips = 0;
    this.lastRebalanceTimestamp = null;
    this.totalAssets = this.config.initialAssets;
    this.idleAssets = (this.totalAssets * this.idleStartBips) / 10_000n;

    let remaining = this.totalAssets - this.idleAssets;

    this.runtimeMarkets = this.config.markets.map((m) => ({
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

    for (let i = 0; i < this.runtimeMarkets.length; i++) {
      const market = this.runtimeMarkets[i];
      if (!market) continue;

      if (i < this.runtimeMarkets.length - 1) {
        const alloc = remaining / BigInt(this.runtimeMarkets.length - i);
        market.vaultAssets = alloc;
        remaining -= alloc;
      } else {
        market.vaultAssets = remaining;
      }
    }

    this.injectRowStateIntoMarkets(this.runtimeMarkets, this.dataset.rows[this.rowIndex]!);
    this.totalAssets = this.idleAssets + bigintSum(this.runtimeMarkets.map((m) => m.vaultAssets));

    return this.buildState();
  }

  getState(): RlState {
    return this.buildState();
  }

  step(action: RlAction): EnvStepResult {
    const row = this.dataset.rows[this.rowIndex];
    if (!row) {
      throw new Error(`Missing dataset row at index ${this.rowIndex}`);
    }

    this.injectRowStateIntoMarkets(this.runtimeMarkets, row);

    const totalAssetsBefore =
      this.idleAssets + bigintSum(this.runtimeMarkets.map((m) => m.vaultAssets));

    const rebalanceResult = this.applyTargetWeights(action, row, totalAssetsBefore);
    this.idleAssets = rebalanceResult.idleAssetsAfter;

    let grossYieldAssets = 0n;
    for (const market of this.runtimeMarkets) {
      const d = row.markets[market.id];
      const apyBips = this.toNumberSafeField(d?.supplyApyBips);
      const yieldAssets = calcHourlyYieldFromApyBips(market.vaultAssets, apyBips);
      market.vaultAssets += yieldAssets;
      grossYieldAssets += yieldAssets;
    }

    const totalAssetsAfter =
      this.idleAssets + bigintSum(this.runtimeMarkets.map((m) => m.vaultAssets));

    this.totalAssets = totalAssetsAfter;

    const turnoverBips =
      totalAssetsBefore > 0n
        ? Number((rebalanceResult.turnoverAssets * 10_000n) / totalAssetsBefore)
        : 0;

    this.lastTurnoverAssets = rebalanceResult.turnoverAssets;
    this.lastTurnoverBips = turnoverBips;

    const reward = this.computeReward({
      grossYieldAssets,
      gasCostAssets: rebalanceResult.gasCostAssets,
      turnoverAssets: rebalanceResult.turnoverAssets,
      totalAssetsBefore,
    });

    this.rowIndex += 1;
    const done = this.rowIndex >= this.dataset.rows.length;

    return {
      state: done ? this.buildTerminalState(row.timestamp) : this.buildState(),
      reward,
      done,
      info: {
        grossYieldAssets,
        gasCostAssets: rebalanceResult.gasCostAssets,
        turnoverAssets: rebalanceResult.turnoverAssets,
        turnoverBips,
        rebalanced: rebalanceResult.rebalanced,
        totalAssetsBefore,
        totalAssetsAfter,
        idleAssetsAfter: this.idleAssets,
        weightsBips: computeWeightsBips(this.runtimeMarkets, this.idleAssets, totalAssetsAfter),
      },
    };
  }

  runPolicy(policy: AllocationPolicy) {
    let state = this.reset();

    let totalReward = 0;
    let totalGasAssets = 0n;
    let totalGrossYieldAssets = 0n;
    let totalRebalances = 0;

    while (true) {
      const action = policy.decide(state);
      const step = this.step(action);

      totalReward += step.reward;
      totalGasAssets += step.info.gasCostAssets;
      totalGrossYieldAssets += step.info.grossYieldAssets;
      if (step.info.rebalanced) totalRebalances += 1;

      if (step.done) {
        return {
          finalAssets: step.info.totalAssetsAfter,
          totalReward,
          totalGasAssets,
          totalGrossYieldAssets,
          totalRebalances,
        };
      }

      state = step.state;
    }
  }

  private applyTargetWeights(
    action: RlAction,
    row: DatasetRow,
    totalAssetsBefore: bigint,
  ) {
    const weights = action.targetWeightBips;
    const marketIds = this.runtimeMarkets.map((m) => m.id.toLowerCase());

    const MIN_DELTA_BIPS = 10n; // 0.1%
    const REBALANCE_THRESHOLD_BIPS = 200n; // 2.0%
    const REBALANCE_COOLDOWN_SECONDS = 6 * 60 * 60; // 6 hours

    let sum = 0;
    for (const marketId of marketIds) {
      const w = weights[marketId] ?? 0;
      if (!Number.isFinite(w) || w < 0) {
        throw new Error(`Invalid weight for ${marketId}: ${w}`);
      }
      sum += w;
    }

    if (sum > 10_000) {
      throw new Error(`Target market weights exceed 10000 bips: got ${sum}`);
    }

    const currentTimestamp = row.timestamp;
    const cooldownActive =
      this.lastRebalanceTimestamp !== null &&
      currentTimestamp - this.lastRebalanceTimestamp < REBALANCE_COOLDOWN_SECONDS;

    const targetIdleBips = 10_000 - sum;
    const targetIdleAssets = (totalAssetsBefore * BigInt(targetIdleBips)) / 10_000n;
    const marketBudgetAssets = totalAssetsBefore - targetIdleAssets;

    const targetAmounts = new Map<string, bigint>();
    let assigned = 0n;

    for (let i = 0; i < marketIds.length; i++) {
      const marketId = marketIds[i];
      if (!marketId) continue;

      const w = BigInt(weights[marketId] ?? 0);
      const amount =
        i < marketIds.length - 1
          ? sum === 0
            ? 0n
            : (marketBudgetAssets * w) / BigInt(sum)
          : marketBudgetAssets - assigned;

      targetAmounts.set(marketId, amount);
      assigned += amount;
    }

    const shouldMove = (deltaAssets: bigint): boolean => {
      if (deltaAssets <= 0n || totalAssetsBefore <= 0n) return false;

      const deltaBips = (deltaAssets * 10_000n) / totalAssetsBefore;
      if (deltaBips < MIN_DELTA_BIPS) return false;
      if (deltaBips < REBALANCE_THRESHOLD_BIPS) return false;

      return true;
    };

    let turnoverAssets = 0n;
    let allocationCount = 0;
    let deallocationCount = 0;

    if (!cooldownActive) {
      for (const market of this.runtimeMarkets) {
        const target = targetAmounts.get(market.id) ?? 0n;

        if (market.vaultAssets > target) {
          const amount = market.vaultAssets - target;
          if (!shouldMove(amount)) continue;

          market.vaultAssets -= amount;
          this.idleAssets += amount;
          turnoverAssets += amount;
          deallocationCount += 1;
        }
      }

      for (const market of this.runtimeMarkets) {
        const target = targetAmounts.get(market.id) ?? 0n;

        if (target > market.vaultAssets) {
          const needed = target - market.vaultAssets;
          if (!shouldMove(needed)) continue;

          const amount = needed > this.idleAssets ? this.idleAssets : needed;
          if (amount <= 0n) continue;

          market.vaultAssets += amount;
          this.idleAssets -= amount;
          turnoverAssets += amount;
          allocationCount += 1;
        }
      }
    }

    const rebalanced = allocationCount + deallocationCount > 0;

    let gasCostAssets = 0n;
    if (rebalanced) {
      const gasPriceWei = this.toBigIntSafe(row.gas?.gasPriceWeiP50);
      const totalOps = BigInt(allocationCount + deallocationCount);
      const gasWei = this.gasUnitsPerReallocation * totalOps * gasPriceWei;

      const ETH_PRICE_USDC_6 = 3_000n * ASSET_DECIMALS;
      gasCostAssets = (gasWei * ETH_PRICE_USDC_6) / 1_000_000_000_000_000_000n;

      this.idleAssets = clampMinBigint(this.idleAssets - gasCostAssets, 0n);
      this.lastRebalanceTimestamp = currentTimestamp;
    }

    return {
      idleAssetsAfter: this.idleAssets,
      gasCostAssets,
      turnoverAssets,
      allocationCount,
      deallocationCount,
      rebalanced,
    };
  }

  private buildState(): RlState {
    const row = this.dataset.rows[this.rowIndex];
    if (!row) {
      throw new Error(`Missing dataset row at index ${this.rowIndex}`);
    }

    const totalAssets =
      this.idleAssets + bigintSum(this.runtimeMarkets.map((m) => m.vaultAssets));

    const weights = computeWeightsBips(this.runtimeMarkets, this.idleAssets, totalAssets);

    return {
      timestamp: row.timestamp,
      markets: this.runtimeMarkets.map((market) => ({
        marketId: market.id.toLowerCase(),
        supplyApyBips: market.state.supplyApyBips ?? 0,
        borrowApyBips: market.state.borrowApyBips ?? 0,
        utilizationBips: market.state.utilizationBips ?? 0,
        totalSupplyAssets: Number(market.state.totalSupplyAssets),
        totalBorrowAssets: Number(market.state.totalBorrowAssets),
        currentWeightBips: weights[market.id.toLowerCase()] ?? 0,
      })),
      vault: {
        totalAssets: Number(totalAssets),
        idleAssets: Number(this.idleAssets),
        idleWeightBips: weights["0xidle"] ?? 0,
        gasPriceWei: Number(this.toBigIntSafe(row.gas?.gasPriceWeiP50)),
        lastTurnoverAssets: Number(this.lastTurnoverAssets),
        lastTurnoverBips: this.lastTurnoverBips,
      },
    };
  }

  private buildTerminalState(timestamp: number): RlState {
    const totalAssets =
      this.idleAssets + bigintSum(this.runtimeMarkets.map((m) => m.vaultAssets));
    const weights = computeWeightsBips(this.runtimeMarkets, this.idleAssets, totalAssets);

    return {
      timestamp,
      markets: this.runtimeMarkets.map((market) => ({
        marketId: market.id.toLowerCase(),
        supplyApyBips: market.state.supplyApyBips ?? 0,
        borrowApyBips: market.state.borrowApyBips ?? 0,
        utilizationBips: market.state.utilizationBips ?? 0,
        totalSupplyAssets: Number(market.state.totalSupplyAssets),
        totalBorrowAssets: Number(market.state.totalBorrowAssets),
        currentWeightBips: weights[market.id.toLowerCase()] ?? 0,
      })),
      vault: {
        totalAssets: Number(totalAssets),
        idleAssets: Number(this.idleAssets),
        idleWeightBips: weights["0xidle"] ?? 0,
        gasPriceWei: 0,
        lastTurnoverAssets: Number(this.lastTurnoverAssets),
        lastTurnoverBips: this.lastTurnoverBips,
      },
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

  private computeReward(params: {
    grossYieldAssets: bigint;
    gasCostAssets: bigint;
    turnoverAssets: bigint;
    totalAssetsBefore: bigint;
  }): number {
    const grossYield = Number(params.grossYieldAssets) / 1e6;
    const gasCost = Number(params.gasCostAssets) / 1e6;

    const turnoverRatio =
      params.totalAssetsBefore > 0n
        ? Number(params.turnoverAssets) / Number(params.totalAssetsBefore)
        : 0;

    const turnoverPenalty =
      (this.config.turnoverPenaltyCoeff ?? 0.01) * turnoverRatio;

    const gasPenalty =
      (this.config.gasPenaltyCoeff ?? 1.0) * gasCost;

    return grossYield - gasPenalty - turnoverPenalty;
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