  // src/rl/policies.ts

  import type { AllocationPolicy, RlAction, RlState } from "./env";

  const IDLE = "0xidle";
  const BIPS_DENOMINATOR = 10_000;
  const IDLE_WEIGHT_BIPS = 1_000;
  const REBALANCE_THRESHOLD_BIPS = 200;

  const MARKET_IDS = {
    YOUSD_USDC: "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
    WETH_USDC: "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
    CBBTC_USDC: "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
  } as const;

  const MAX_WEIGHT_BIPS_BY_MARKET: Record<string, number> = {
    ["0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137"]: 7_000,
    ["0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda"]: 9_000,
    ["0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836"]: 9_000,
  };

  type StaticMode = "equal" | "tvlWeighted";
  type RuleMode = "apyChasing" | "apyTvl" | "balanced";

  type MarketObs = RlState["markets"][number];

  function sortedMarkets(state: RlState): MarketObs[] {
    return [...state.markets].sort((a, b) => a.marketId.localeCompare(b.marketId));
  }

  function currentWeightsWithIdle(state: RlState): Record<string, number> {
    const out: Record<string, number> = {};
    for (const m of state.markets) out[m.marketId] = m.currentWeightBips;
    out[IDLE] = state.vault.idleWeightBips;
    return out;
  }

  function stripIdle(weights: Record<string, number>): Record<string, number> {
    return Object.fromEntries(Object.entries(weights).filter(([k]) => k !== IDLE));
  }

  function maxAbsShift(a: Record<string, number>, b: Record<string, number>): number {
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    let max = 0;
    for (const k of keys) {
      const diff = Math.abs((a[k] ?? 0) - (b[k] ?? 0));
      if (diff > max) max = diff;
    }
    return max;
  }

  function normalizeScores(
    scores: Record<string, number>,
    orderedMarketIds: string[],
    allocatableWeight: number,
  ): Record<string, number> {
    const totalScore = Object.values(scores).reduce((s, x) => s + x, 0);
    const out: Record<string, number> = {};

    if (totalScore <= 0) {
      let assigned = 0;
      for (let i = 0; i < orderedMarketIds.length; i++) {
        const marketId = orderedMarketIds[i]!;
        const w =
          i < orderedMarketIds.length - 1
            ? Math.floor(allocatableWeight / orderedMarketIds.length)
            : allocatableWeight - assigned;
        out[marketId] = w;
        assigned += w;
      }
      return out;
    }

    let assigned = 0;
    for (let i = 0; i < orderedMarketIds.length; i++) {
      const marketId = orderedMarketIds[i]!;
      if (i < orderedMarketIds.length - 1) {
        const w = Math.floor((allocatableWeight * (scores[marketId] ?? 0)) / totalScore);
        out[marketId] = w;
        assigned += w;
      } else {
        out[marketId] = allocatableWeight - assigned;
      }
    }

    return out;
  }

  function applyMarketCaps(
    rawWeightsBips: Record<string, number>,
    marketIds: string[],
  ): Record<string, number> {
    const cappedWeights: Record<string, number> = {};
    const allocatableWeight = BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS;

    let cappedSum = 0;
    const uncappedMarkets: string[] = [];

    for (const marketId of marketIds) {
      const rawWeight = rawWeightsBips[marketId] ?? 0;
      const cap = MAX_WEIGHT_BIPS_BY_MARKET[marketId] ?? 9_000;

      const capped = Math.min(rawWeight, cap);
      cappedWeights[marketId] = capped;
      cappedSum += capped;

      if (rawWeight < cap) {
        uncappedMarkets.push(marketId);
      }
    }

    let remaining = allocatableWeight - cappedSum;

    if (remaining > 0 && uncappedMarkets.length > 0) {
      const totalRawUncapped = uncappedMarkets.reduce(
        (sum, marketId) => sum + (rawWeightsBips[marketId] ?? 0),
        0,
      );

      let assignedExtra = 0;

      for (let i = 0; i < uncappedMarkets.length; i++) {
        const marketId = uncappedMarkets[i]!;
        const current = cappedWeights[marketId] ?? 0;
        const cap = MAX_WEIGHT_BIPS_BY_MARKET[marketId] ?? 9_000;
        const capacity = cap - current;

        if (capacity <= 0) continue;

        let extra: number;
        if (i < uncappedMarkets.length - 1 && totalRawUncapped > 0) {
          const rawWeight = rawWeightsBips[marketId] ?? 0;
          extra = Math.floor((remaining * rawWeight) / totalRawUncapped);
        } else {
          extra = remaining - assignedExtra;
        }

        extra = Math.min(extra, capacity);
        cappedWeights[marketId] = current + extra;
        assignedExtra += extra;
      }
    }

    cappedWeights[IDLE] = IDLE_WEIGHT_BIPS;
    return cappedWeights;
  }

  function toAction(weightsWithIdle: Record<string, number>): RlAction {
    return {
      targetWeightBips: stripIdle(weightsWithIdle),
    };
  }

  export class StaticPolicyAdapter implements AllocationPolicy {
    constructor(private readonly mode: StaticMode = "equal") {}

    decide(state: RlState): RlAction {
      const markets = sortedMarkets(state);
      const allocatableWeight = BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS;

      let rawTargetWeightsBips: Record<string, number> = {};

      if (this.mode === "tvlWeighted") {
        const totalTvl = markets.reduce((sum, market) => sum + market.totalSupplyAssets, 0);

        if (totalTvl <= 0) {
          rawTargetWeightsBips = this.buildEqual(markets, allocatableWeight);
        } else {
          let assigned = 0;
          for (let i = 0; i < markets.length; i++) {
            const market = markets[i]!;
            if (i < markets.length - 1) {
              const weight = Math.floor((allocatableWeight * market.totalSupplyAssets) / totalTvl);
              rawTargetWeightsBips[market.marketId] = weight;
              assigned += weight;
            } else {
              rawTargetWeightsBips[market.marketId] = allocatableWeight - assigned;
            }
          }
          rawTargetWeightsBips[IDLE] = IDLE_WEIGHT_BIPS;
        }
      } else {
        rawTargetWeightsBips = this.buildEqual(markets, allocatableWeight);
      }

      const capped = applyMarketCaps(
        stripIdle(rawTargetWeightsBips),
        markets.map((m) => m.marketId),
      );

      const current = currentWeightsWithIdle(state);
      if (maxAbsShift(current, capped) < REBALANCE_THRESHOLD_BIPS) {
        return toAction(current);
      }

      return toAction(capped);
    }

    private buildEqual(markets: MarketObs[], allocatableWeight: number): Record<string, number> {
      const targetWeightsBips: Record<string, number> = {};
      let assigned = 0;

      for (let i = 0; i < markets.length; i++) {
        const market = markets[i]!;
        if (i < markets.length - 1) {
          const weight = Math.floor(allocatableWeight / markets.length);
          targetWeightsBips[market.marketId] = weight;
          assigned += weight;
        } else {
          targetWeightsBips[market.marketId] = allocatableWeight - assigned;
        }
      }

      targetWeightsBips[IDLE] = IDLE_WEIGHT_BIPS;
      return targetWeightsBips;
    }
  }

  export class RulePolicyAdapter implements AllocationPolicy {
    constructor(private readonly mode: RuleMode = "apyChasing") {}

    decide(state: RlState): RlAction {
      const markets = sortedMarkets(state);
      const allocatableWeight = BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS;

      let rawTargetWeightsBips: Record<string, number>;

      switch (this.mode) {
        case "apyChasing":
          rawTargetWeightsBips = this.buildApyChasing(markets, allocatableWeight);
          break;
        case "apyTvl":
          rawTargetWeightsBips = this.buildScoreBased(markets, allocatableWeight, "apyTvl");
          break;
        case "balanced":
        default:
          rawTargetWeightsBips = this.buildScoreBased(markets, allocatableWeight, "balanced");
          break;
      }

      const capped = applyMarketCaps(
        stripIdle(rawTargetWeightsBips),
        markets.map((m) => m.marketId),
      );

      const current = currentWeightsWithIdle(state);
      if (maxAbsShift(current, capped) < REBALANCE_THRESHOLD_BIPS) {
        return toAction(current);
      }

      return toAction(capped);
    }

    private buildApyChasing(markets: MarketObs[], allocatableWeight: number) {
      const targetWeightsBips: Record<string, number> = {};
      if (markets.length === 0) {
        targetWeightsBips[IDLE] = BIPS_DENOMINATOR;
        return targetWeightsBips;
      }

      let bestMarket: MarketObs | null = null;
      let bestApy = -Infinity;

      for (const market of markets) {
        const apy = this.getSupplyApyDecimal(market);
        if (apy > bestApy) {
          bestApy = apy;
          bestMarket = market;
        }
      }

      for (const market of markets) {
        targetWeightsBips[market.marketId] = 0;
      }

      if (bestMarket) {
        targetWeightsBips[bestMarket.marketId] = allocatableWeight;
      }

      targetWeightsBips[IDLE] = IDLE_WEIGHT_BIPS;
      return targetWeightsBips;
    }

    private buildScoreBased(
      markets: MarketObs[],
      allocatableWeight: number,
      mode: "apyTvl" | "balanced",
    ) {
      const scores: Record<string, number> = {};

      for (const market of markets) {
        const currentWeightBips = market.currentWeightBips;
        scores[market.marketId] =
          mode === "apyTvl"
            ? this.computeApyTvlScore(market, currentWeightBips)
            : this.computeBalancedScore(market, currentWeightBips);
      }

      const normalized = normalizeScores(
        scores,
        markets.map((m) => m.marketId),
        allocatableWeight,
      );

      normalized[IDLE] = IDLE_WEIGHT_BIPS;
      return normalized;
    }

    private computeApyTvlScore(market: MarketObs, currentWeightBips: number): number {
      const apy = this.getSupplyApyDecimal(market);
      const tvl = this.getTotalSupplyNumber(market);

      const apyScore = Math.max(apy, 0.0001);
      const tvlScore = Math.log10(tvl + 1);
      const stickinessMultiplier = 1.0 + 0.05 * (currentWeightBips / 10_000);

      return apyScore * stickinessMultiplier + 0.01 * tvlScore;
    }

    private computeBalancedScore(market: MarketObs, currentWeightBips: number): number {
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
      else if (utilization >= 0.80) utilMultiplier = 1.0;
      else if (utilization >= 0.60) utilMultiplier = 1.05;
      else utilMultiplier = 0.95;

      const stickinessMultiplier = 1.0 + 0.10 * (currentWeightBips / 10_000);

      return apyScore * utilMultiplier * stickinessMultiplier + tvlBonus;
    }

    private getSupplyApyDecimal(market: MarketObs): number {
      return market.supplyApyBips / 10_000;
    }

    private getUtilizationDecimal(market: MarketObs): number {
      return market.utilizationBips / 10_000;
    }

    private getTotalSupplyNumber(market: MarketObs): number {
      return market.totalSupplyAssets > 0 ? market.totalSupplyAssets : 1;
    }
  }