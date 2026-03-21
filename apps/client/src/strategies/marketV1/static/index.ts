import { VaultV2Data, ReallocationAction, MarketV1Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

const IDLE = "0xidle";
const BIPS_DENOMINATOR = 10_000n;
const IDLE_WEIGHT_BIPS = 1_000n; // 10%
const MIN_DELTA_BIPS = 10n; // 0.1%
const REBALANCE_THRESHOLD_BIPS = 200n; // 2.0%

const MARKET_IDS = {
  YOUSD_USDC: "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
  WETH_USDC: "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
  CBBTC_USDC: "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
} as const;

const MAX_WEIGHT_BIPS_BY_MARKET: Record<string, bigint> = {
  [MARKET_IDS.YOUSD_USDC]: 7_000n, // 70%
  [MARKET_IDS.WETH_USDC]: 9_000n,  // 90%
  [MARKET_IDS.CBBTC_USDC]: 9_000n, // 90%
};

type StaticMode = "equal" | "tvlWeighted";

export class StaticStrategy implements Strategy {
  constructor(private readonly mode: StaticMode = "equal") {}

  findReallocation(vaultData: VaultV2Data) {
    const markets = vaultData.marketsV1Data.markets.filter((m) => m.caps.absolute > 0n);

    if (markets.length === 0) return null;

    const totalAllocatedAssets = markets.reduce((sum, market) => sum + market.vaultAssets, 0n);
    const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;

    if (totalAllocatableAssets <= 0n) return null;

    const idleTargetAssets = (totalAllocatableAssets * IDLE_WEIGHT_BIPS) / BIPS_DENOMINATOR;
    const marketBudgetAssets = totalAllocatableAssets - idleTargetAssets;

    const rawTargetWeightsBips =
      this.mode === "tvlWeighted"
        ? this.buildTvlWeightedTargetWeightsBips(markets)
        : this.buildEqualTargetWeightsBips(markets);

    const cappedTargetWeightsBips = this.applyMarketCaps(rawTargetWeightsBips, markets);

    console.log("static.mode", this.mode);
    console.log("static.rawTargetWeightsBips", rawTargetWeightsBips);
    console.log("static.cappedTargetWeightsBips", cappedTargetWeightsBips);
    console.log("static.totalAllocatableAssets", totalAllocatableAssets.toString());
    console.log("static.idleTargetAssets", idleTargetAssets.toString());
    console.log("static.marketBudgetAssets", marketBudgetAssets.toString());

    const targetAmountsAssets = this.computeTargetAmountsAssets(
      markets,
      marketBudgetAssets,
      cappedTargetWeightsBips,
    );

    console.log(
      "static.targetAmountsAssets",
      Object.fromEntries([...targetAmountsAssets.entries()].map(([k, v]) => [k, v.toString()])),
    );

    const allocations: ReallocationAction[] = [];
    const deallocations: ReallocationAction[] = [];

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const currentAssets = market.vaultAssets;
      const targetAssets = targetAmountsAssets.get(marketId) ?? 0n;

      console.log("static.marketDiff", {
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

  private buildEqualTargetWeightsBips(markets: MarketV1Data[]): Record<string, number> {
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

  private buildTvlWeightedTargetWeightsBips(markets: MarketV1Data[]): Record<string, number> {
    const targetWeightsBips: Record<string, number> = {};
    const allocatableWeight = Number(BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS);

    const totalTvl = markets.reduce((sum, market) => sum + market.state.totalSupplyAssets, 0n);

    if (totalTvl <= 0n) {
      return this.buildEqualTargetWeightsBips(markets);
    }

    let assigned = 0;

    for (let i = 0; i < markets.length; i++) {
      const market = markets[i];
      if (!market) continue;

      const marketId = market.id.toLowerCase();

      if (i < markets.length - 1) {
        const weight = Number((BigInt(allocatableWeight) * market.state.totalSupplyAssets) / totalTvl);
        targetWeightsBips[marketId] = weight;
        assigned += weight;
      } else {
        targetWeightsBips[marketId] = allocatableWeight - assigned;
      }
    }

    targetWeightsBips[IDLE] = Number(IDLE_WEIGHT_BIPS);
    return targetWeightsBips;
  }

  private applyMarketCaps(
    rawWeightsBips: Record<string, number>,
    markets: MarketV1Data[],
  ): Record<string, number> {
    const cappedWeights: Record<string, number> = {};
    const allocatableWeight = BIPS_DENOMINATOR - IDLE_WEIGHT_BIPS;

    let cappedSum = 0n;
    const uncappedMarkets: string[] = [];

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const rawWeight = BigInt(rawWeightsBips[marketId] ?? 0);
      const cap = MAX_WEIGHT_BIPS_BY_MARKET[marketId] ?? 9_000n;

      const capped = rawWeight > cap ? cap : rawWeight;
      cappedWeights[marketId] = Number(capped);
      cappedSum += capped;

      if (rawWeight < cap) {
        uncappedMarkets.push(marketId);
      }
    }

    let remaining = allocatableWeight - cappedSum;

    if (remaining > 0n && uncappedMarkets.length > 0) {
      const totalRawUncapped = uncappedMarkets.reduce(
        (sum, marketId) => sum + BigInt(rawWeightsBips[marketId] ?? 0),
        0n,
      );

      let assignedExtra = 0n;

      for (let i = 0; i < uncappedMarkets.length; i++) {
        const marketId = uncappedMarkets[i];
        if (!marketId) continue;

        const current = BigInt(cappedWeights[marketId] ?? 0);
        const cap = MAX_WEIGHT_BIPS_BY_MARKET[marketId] ?? 9_000n;
        const capacity = cap - current;

        if (capacity <= 0n) continue;

        let extra: bigint;
        if (i < uncappedMarkets.length - 1 && totalRawUncapped > 0n) {
          const rawWeight = BigInt(rawWeightsBips[marketId] ?? 0);
          extra = (remaining * rawWeight) / totalRawUncapped;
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
      const recipientMarketIds = markets
        .map((m) => m.id.toLowerCase())
        .filter((marketId) => (targetWeightsBips[marketId] ?? 0) > 0);

      const recipients =
        recipientMarketIds.length > 0
          ? recipientMarketIds
          : markets.map((m) => m.id.toLowerCase());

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