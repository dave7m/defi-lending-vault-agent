import { VaultV2Data, ReallocationAction, MarketV1Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

const IDLE = "0xidle";
const BIPS_DENOMINATOR = 10_000n;

// Portfolio controls
const IDLE_WEIGHT_BIPS = 1_000n; // 10% idle
const MIN_DELTA_BIPS = 10n; // 0.1%
const REBALANCE_THRESHOLD_BIPS = 200n // 2.0%
const REBALANCE_COOLDOWN_SECONDS = 6 * 60 * 60; // 6 hours

// Market IDs
const MARKET_IDS = {
  WETH_USDC: "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
  YOUSD_USDC: "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
  CBBTC_USDC: "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
} as const;

// Hard allocation caps over total assets
const MAX_WEIGHT_BIPS_BY_MARKET: Record<string, bigint> = {
  [MARKET_IDS.YOUSD_USDC]: 7_000n, // 70%
  [MARKET_IDS.WETH_USDC]: 9_000n, // 90%
  [MARKET_IDS.CBBTC_USDC]: 9_000n, // 90%
};

type RuleMode = "apyChasing" | "apyTvl" | "balanced";

export class RuleBasedStrategy implements Strategy {
  constructor(private readonly mode: RuleMode = "apyChasing") {}

  findReallocation(vaultData: VaultV2Data) {
    const markets = vaultData.marketsV1Data.markets.filter((m) => m.caps.absolute > 0n);

    if (markets.length === 0) return null;

    const totalAllocatedAssets = markets.reduce((sum, market) => sum + market.vaultAssets, 0n);
    const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;

    if (totalAllocatableAssets <= 0n) return null;

    const idleTargetAssets = (totalAllocatableAssets * IDLE_WEIGHT_BIPS) / BIPS_DENOMINATOR;
    const marketBudgetAssets = totalAllocatableAssets - idleTargetAssets;

    const rawTargetWeightsBips = this.buildTargetWeightsBips(markets, vaultData);
    const cappedTargetWeightsBips = this.applyMarketCaps(rawTargetWeightsBips, markets);

    console.log("ruleBased.mode", this.mode);
    console.log("ruleBased.rawTargetWeightsBips", rawTargetWeightsBips);
    console.log("ruleBased.cappedTargetWeightsBips", cappedTargetWeightsBips);
    console.log("ruleBased.totalAllocatableAssets", totalAllocatableAssets.toString());
    console.log("ruleBased.idleTargetAssets", idleTargetAssets.toString());
    console.log("ruleBased.marketBudgetAssets", marketBudgetAssets.toString());

    const targetAmountsAssets = this.computeTargetAmountsAssets(
      markets,
      marketBudgetAssets,
      cappedTargetWeightsBips,
    );

    console.log(
      "ruleBased.targetAmountsAssets",
      Object.fromEntries([...targetAmountsAssets.entries()].map(([k, v]) => [k, v.toString()])),
    );

    const allocations: ReallocationAction[] = [];
    const deallocations: ReallocationAction[] = [];

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const currentAssets = market.vaultAssets;
      const targetAssets = targetAmountsAssets.get(marketId) ?? 0n;

      console.log("ruleBased.marketDiff", {
        marketId,
        currentAssets: currentAssets.toString(),
        targetAssets: targetAssets.toString(),
      });

      if (currentAssets > targetAssets) {
        const assets = currentAssets - targetAssets;
        if (!this.shouldRebalance(assets, totalAllocatableAssets)) continue;

        deallocations.push({
          adapterAddress: vaultData.marketsV1Data.adapterAddress,
          data: encodeMarketParamsV1(market.params),
          assets,
        });
      } else if (targetAssets > currentAssets) {
        const assets = targetAssets - currentAssets;
        if (!this.shouldRebalance(assets, totalAllocatableAssets)) continue;

        allocations.push({
          adapterAddress: vaultData.marketsV1Data.adapterAddress,
          data: encodeMarketParamsV1(market.params),
          assets,
        });
      }
    }

    if (allocations.length === 0 && deallocations.length === 0) return null;

    return {
      allocations,
      deallocations,
    };
  }

  private buildTargetWeightsBips(
    markets: MarketV1Data[],
    vaultData: VaultV2Data,
  ): Record<string, number> {
    switch (this.mode) {
      case "apyChasing":
        return this.buildApyChasingWeightsBips(markets);
      case "apyTvl":
        return this.buildScoreBasedWeightsBips(markets, vaultData, "apyTvl");
      case "balanced":
      default:
        return this.buildScoreBasedWeightsBips(markets, vaultData, "balanced");
    }
  }

  /**
   * Strategy I:
   * Put everything into the market with the highest APY,
   * but later capped by applyMarketCaps():
   * - yoUSD max 70%
   * - others max 90%
   */
  private buildApyChasingWeightsBips(markets: MarketV1Data[]): Record<string, number> {
    const targetWeightsBips: Record<string, number> = {};
    const allocatableWeight = Number(BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS);

    if (markets.length === 0) {
      targetWeightsBips[IDLE] = Number(BIPS_DENOMINATOR);
      return targetWeightsBips;
    }

    let bestMarket: MarketV1Data | null = null;
    let bestApy = -Infinity;

    for (const market of markets) {
      const apy = this.getSupplyApyDecimal(market);
      if (apy > bestApy) {
        bestApy = apy;
        bestMarket = market;
      }
    }

    for (const market of markets) {
      targetWeightsBips[market.id.toLowerCase()] = 0;
    }

    if (bestMarket) {
      targetWeightsBips[bestMarket.id.toLowerCase()] = allocatableWeight;
    }

    targetWeightsBips[IDLE] = Number(IDLE_WEIGHT_BIPS);
    return targetWeightsBips;
  }

  /**
   * Strategy II / III:
   * score-based allocation using APY, TVL, utilization, and stickiness.
   */
  private buildScoreBasedWeightsBips(
    markets: MarketV1Data[],
    vaultData: VaultV2Data,
    mode: "apyTvl" | "balanced",
  ): Record<string, number> {
    const targetWeightsBips: Record<string, number> = {};
    const allocatableWeight = Number(BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS);
    const totalAssets = vaultData.totalAssets > 0n ? vaultData.totalAssets : 1n;

    const scores: Record<string, number> = {};

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const currentWeightBips = Number((market.vaultAssets * BIPS_DENOMINATOR) / totalAssets);

      scores[marketId] =
        mode === "apyTvl"
          ? this.computeApyTvlScore(market, currentWeightBips)
          : this.computeBalancedScore(market, currentWeightBips);
    }

    console.log("ruleBased.scores", scores);

    const totalScore = Object.values(scores).reduce((sum, x) => sum + x, 0);

    if (totalScore <= 0) {
      return this.buildEqualFallbackWeightsBips(markets);
    }

    let assigned = 0;

    for (let i = 0; i < markets.length; i++) {
      const market = markets[i];
      if (!market) continue;

      const marketId = market.id.toLowerCase();

      if (i < markets.length - 1) {
        const score = scores[marketId] ?? 0;
        const weight = Math.floor((allocatableWeight * score) / totalScore);
        targetWeightsBips[marketId] = weight;
        assigned += weight;
      } else {
        targetWeightsBips[marketId] = allocatableWeight - assigned;
      }
    }

    targetWeightsBips[IDLE] = Number(IDLE_WEIGHT_BIPS);
    return targetWeightsBips;
  }

  private buildEqualFallbackWeightsBips(markets: MarketV1Data[]): Record<string, number> {
    const targetWeightsBips: Record<string, number> = {};
    const allocatableWeight = Number(BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS);

    let assigned = 0;

    for (let i = 0; i < markets.length; i++) {
      const market = markets[i];
      if (!market) continue;

      const marketId = market.id.toLowerCase();

      if (i < markets.length - 1) {
        const weight = Math.floor(allocatableWeight / markets.length);
        targetWeightsBips[marketId] = weight;
        assigned += weight;
      } else {
        targetWeightsBips[marketId] = allocatableWeight - assigned;
      }
    }

    targetWeightsBips[IDLE] = Number(IDLE_WEIGHT_BIPS);
    return targetWeightsBips;
  }

  /**
   * Strategy II:
   * APY + TVL
   */
  private computeApyTvlScore(market: MarketV1Data, currentWeightBips: number): number {
    const apy = this.getSupplyApyDecimal(market);
    const tvl = this.getTotalSupplyNumber(market);

    const apyScore = Math.max(apy, 0.0001);
    const tvlScore = Math.log10(tvl + 1);

    // small stickiness to avoid unnecessary flips
    const stickinessMultiplier = 1.0 + 0.05 * (currentWeightBips / 10_000);

    return apyScore * stickinessMultiplier + 0.01 * tvlScore;
  }

  /**
   * Strategy III:
   * APY + TVL + utilization penalty + stickiness
   */
  private computeBalancedScore(market: MarketV1Data, currentWeightBips: number): number {
    const apy = this.getSupplyApyDecimal(market);
    const tvl = this.getTotalSupplyNumber(market);
    const utilization = this.getUtilizationDecimal(market);

    const apyScore = Math.max(apy, 0.0001);
    const tvlBonus = 0.01 * Math.log10(tvl + 1);

    let utilMultiplier = 1.0;
    if (utilization >= 0.99) utilMultiplier = 0.05;
    else if (utilization >= 0.97) utilMultiplier = 0.20;
    else if (utilization >= 0.95) utilMultiplier = 0.45;
    else if (utilization >= 0.90) utilMultiplier = 0.80;
    else if (utilization >= 0.80) utilMultiplier = 1.00;
    else if (utilization >= 0.60) utilMultiplier = 1.05;
    else utilMultiplier = 0.95;

    // prefer not to churn the whole book every hour
    const stickinessMultiplier = 1.0 + 0.10 * (currentWeightBips / 10_000);

    return apyScore * utilMultiplier * stickinessMultiplier + tvlBonus;
  }

  /**
   * Tries multiple possible runtime fields.
   * This avoids TS errors when MarketStateV1 type does not declare APY fields,
   * while still using them if fetchVaultData includes them at runtime.
   */
  private getSupplyApyDecimal(market: MarketV1Data): number {
    const state = market.state as unknown as Record<string, unknown>;

    const supplyApyBips = state["supplyApyBips"];
    if (typeof supplyApyBips === "number") return supplyApyBips / 10_000;
    if (typeof supplyApyBips === "bigint") return Number(supplyApyBips) / 10_000;

    const supplyApy = state["supplyApy"];
    if (typeof supplyApy === "number") return supplyApy;
    if (typeof supplyApy === "string") {
      const parsed = Number(supplyApy);
      if (Number.isFinite(parsed)) return parsed;
    }

    const liquidityRate = state["liquidityRate"];
    if (typeof liquidityRate === "number") return liquidityRate;
    if (typeof liquidityRate === "string") {
      const parsed = Number(liquidityRate);
      if (Number.isFinite(parsed)) return parsed;
    }

    // final fallback: approximate from utilization
    return this.getUtilizationDecimal(market);
  }

  private getUtilizationDecimal(market: MarketV1Data): number {
    const state = market.state as unknown as Record<string, unknown>;

    const utilizationBips = state["utilizationBips"];
    if (typeof utilizationBips === "number") return utilizationBips / 10_000;
    if (typeof utilizationBips === "bigint") return Number(utilizationBips) / 10_000;

    const totalSupply = market.state.totalSupplyAssets;
    const totalBorrow = market.state.totalBorrowAssets;

    if (totalSupply <= 0n) return 0;
    return Number((totalBorrow * BIPS_DENOMINATOR) / totalSupply) / 10_000;
  }

  private getTotalSupplyNumber(market: MarketV1Data): number {
    const totalSupply = market.state.totalSupplyAssets;
    if (totalSupply <= 0n) return 1;
    return Number(totalSupply);
  }

  private applyMarketCaps(
    rawWeightsBips: Record<string, number>,
    markets: MarketV1Data[],
  ): Record<string, number> {
    const cappedWeights: Record<string, number> = {};
    const allocatableWeight = BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS;

    let cappedSum = 0n;
    const marketsWithRemainingCapacity: string[] = [];

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const rawWeight = BigInt(rawWeightsBips[marketId] ?? 0);
      const cap = MAX_WEIGHT_BIPS_BY_MARKET[marketId] ?? 9_000n;

      const capped = rawWeight > cap ? cap : rawWeight;
      cappedWeights[marketId] = Number(capped);
      cappedSum += capped;

      if (capped < cap) {
        marketsWithRemainingCapacity.push(marketId);
      }
    }

    let remaining = allocatableWeight - cappedSum;

    if (remaining > 0n && marketsWithRemainingCapacity.length > 0) {
      let assignedExtra = 0n;

      for (let i = 0; i < marketsWithRemainingCapacity.length; i++) {
        const marketId = marketsWithRemainingCapacity[i];
        if (!marketId) continue;

        const current = BigInt(cappedWeights[marketId] ?? 0);
        const cap = MAX_WEIGHT_BIPS_BY_MARKET[marketId] ?? 9_000n;
        const capacity = cap - current;

        if (capacity <= 0n) continue;

        let extra: bigint;
        if (i < marketsWithRemainingCapacity.length - 1) {
          extra = remaining / BigInt(marketsWithRemainingCapacity.length - i);
        } else {
          extra = remaining - assignedExtra;
        }

        if (extra > capacity) extra = capacity;

        cappedWeights[marketId] = Number(current + extra);
        assignedExtra += extra;
      }
    }

    cappedWeights[IDLE] = Number(IDLE_WEIGHT_BIPS);
    return cappedWeights;
  }

  private computeTargetAmountsAssets(
    markets: MarketV1Data[],
    marketBudgetAssets: bigint,
    targetWeightsBips: Record<string, number>,
  ): Map<string, bigint> {
    const targetAmountsAssets = new Map<string, bigint>();
    let assignedAssets = 0n;

    const marketWeightSum = markets.reduce(
      (sum, market) => sum + BigInt(targetWeightsBips[market.id.toLowerCase()] ?? 0),
      0n,
    );

    if (marketWeightSum <= 0n) return targetAmountsAssets;

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const weightBips = BigInt(targetWeightsBips[marketId] ?? 0);
      const targetAssets = (marketBudgetAssets * weightBips) / marketWeightSum;

      targetAmountsAssets.set(marketId, targetAssets);
      assignedAssets += targetAssets;
    }

    const remainder = marketBudgetAssets - assignedAssets;

    if (remainder > 0n) {
      const recipients = markets
        .map((m) => m.id.toLowerCase())
        .filter((marketId) => (targetWeightsBips[marketId] ?? 0) > 0);

      const n = BigInt(recipients.length);

      if (n > 0n) {
        const q = remainder / n;
        const r = remainder % n;

        for (let i = 0; i < recipients.length; i++) {
          const marketId = recipients[i];
          if (!marketId) continue;

          const current = targetAmountsAssets.get(marketId) ?? 0n;
          const extra = q + (BigInt(i) < r ? 1n : 0n);
          targetAmountsAssets.set(marketId, current + extra);
        }
      }
    }

    return targetAmountsAssets;
  }

  private shouldRebalance(deltaAssets: bigint, totalAllocatableAssets: bigint): boolean {
    if (!this.meetsMinDeltaBips(deltaAssets, totalAllocatableAssets)) return false;

    const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
    return deltaBips >= REBALANCE_THRESHOLD_BIPS;
  }

  private meetsMinDeltaBips(deltaAssets: bigint, totalAllocatableAssets: bigint): boolean {
    if (deltaAssets <= 0n || totalAllocatableAssets <= 0n) return false;

    const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
    return deltaBips >= MIN_DELTA_BIPS;
  }
}