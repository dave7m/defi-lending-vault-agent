import { MarketV1Data, ReallocationAction, VaultV2Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

type StaticMode = "equal" | "tvlWeighted";

const IDLE_RESERVE_BIPS = 1_000n;
const BIPS_DENOMINATOR = 10_000n;
const ALLOCATABLE_BIPS = BIPS_DENOMINATOR - IDLE_RESERVE_BIPS;
const MIN_DELTA_BIPS = 10n;
const REBALANCE_THRESHOLD_BIPS = 50n;

const MARKET_WEIGHT_CAPS_BIPS: Record<string, bigint> = {
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": 7_000n,
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": 9_000n,
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": 9_000n,
};
const DEFAULT_MARKET_WEIGHT_CAP_BIPS = 9_000n;

export class StaticStrategy implements Strategy {
  constructor(private readonly mode: StaticMode) {}

  findReallocation(vaultData: VaultV2Data) {
    const markets = vaultData.marketsV1Data.markets.filter((market) => market.caps.absolute > 0n);
    if (markets.length === 0) return null;

    const totalAllocatedAssets = markets.reduce((sum, market) => sum + market.vaultAssets, 0n);
    const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;
    if (totalAllocatableAssets <= 0n) return null;
    const idleTargetAssets = (totalAllocatableAssets * IDLE_RESERVE_BIPS) / BIPS_DENOMINATOR;
    const marketBudgetAssets = totalAllocatableAssets - idleTargetAssets;

    const targetWeightsBips =
      this.mode === "equal"
        ? this.buildEqualTargetWeightsBips(markets)
        : this.buildTvlWeightedTargetWeightsBips(markets);

    if (!this.shouldRebalance(markets, totalAllocatableAssets, targetWeightsBips)) return null;

    const targetAmountsAssets = this.computeTargetAmountsAssets(
      markets,
      marketBudgetAssets,
      targetWeightsBips,
    );

    const allocations: ReallocationAction[] = [];
    const deallocations: ReallocationAction[] = [];

    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const currentAssets = market.vaultAssets;
      const targetAssets = targetAmountsAssets.get(marketId) ?? 0n;

      if (currentAssets > targetAssets) {
        const assets = currentAssets - targetAssets;
        if (!this.meetsMinDeltaBips(assets, totalAllocatableAssets)) continue;

        deallocations.push({
          adapterAddress: vaultData.marketsV1Data.adapterAddress,
          data: encodeMarketParamsV1(market.params),
          assets,
        });
        continue;
      }

      if (targetAssets > currentAssets) {
        const assets = targetAssets - currentAssets;
        if (!this.meetsMinDeltaBips(assets, totalAllocatableAssets)) continue;

        allocations.push({
          adapterAddress: vaultData.marketsV1Data.adapterAddress,
          data: encodeMarketParamsV1(market.params),
          assets,
        });
      }
    }

    if (allocations.length === 0 && deallocations.length === 0) return null;
    return { allocations, deallocations };
  }

  private buildEqualTargetWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
    const marketIds = markets.map((market) => market.id.toLowerCase());
    const baseWeights = new Map<string, bigint>();
    const count = BigInt(marketIds.length);
    const baseWeight = ALLOCATABLE_BIPS / count;
    let assigned = 0n;

    for (const [index, marketId] of marketIds.entries()) {
      const weight = index === marketIds.length - 1 ? ALLOCATABLE_BIPS - assigned : baseWeight;
      baseWeights.set(marketId, weight);
      assigned += weight;
    }

    return this.applyMarketCaps(baseWeights, marketIds);
  }

  private buildTvlWeightedTargetWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
    const marketIds = markets.map((market) => market.id.toLowerCase());
    const totalTvl = markets.reduce((sum, market) => sum + market.state.totalSupplyAssets, 0n);

    if (totalTvl <= 0n) {
      return this.buildEqualTargetWeightsBips(markets);
    }

    const baseWeights = new Map<string, bigint>();
    let assigned = 0n;

    for (const [index, market] of markets.entries()) {
      const marketId = market.id.toLowerCase();
      const weight =
        index === markets.length - 1
          ? ALLOCATABLE_BIPS - assigned
          : (ALLOCATABLE_BIPS * market.state.totalSupplyAssets) / totalTvl;
      baseWeights.set(marketId, weight);
      assigned += weight;
    }

    return this.applyMarketCaps(baseWeights, marketIds);
  }

  private applyMarketCaps(
    baseWeights: Map<string, bigint>,
    orderedMarketIds: string[],
  ): Map<string, bigint> {
    const cappedWeights = new Map<string, bigint>();
    let assigned = 0n;

    for (const marketId of orderedMarketIds) {
      const desired = baseWeights.get(marketId) ?? 0n;
      const cap = this.marketWeightCapBips(marketId);
      const weight = desired > cap ? cap : desired;
      cappedWeights.set(marketId, weight);
      assigned += weight;
    }

    let remainder = ALLOCATABLE_BIPS - assigned;
    if (remainder <= 0n) return cappedWeights;

    const expandableMarketIds = orderedMarketIds.filter((marketId) => {
      const current = cappedWeights.get(marketId) ?? 0n;
      return current < this.marketWeightCapBips(marketId);
    });

    for (const marketId of expandableMarketIds) {
      if (remainder <= 0n) break;

      const current = cappedWeights.get(marketId) ?? 0n;
      const room = this.marketWeightCapBips(marketId) - current;
      const increment = room < remainder ? room : remainder;
      cappedWeights.set(marketId, current + increment);
      remainder -= increment;
    }

    return cappedWeights;
  }

  private computeTargetAmountsAssets(
    markets: MarketV1Data[],
    marketBudgetAssets: bigint,
    targetWeightsBips: Map<string, bigint>,
  ): Map<string, bigint> {
    const targetAmountsAssets = new Map<string, bigint>();
    let assignedAssets = 0n;
    const marketWeightSum = markets.reduce(
      (sum, market) => sum + (targetWeightsBips.get(market.id.toLowerCase()) ?? 0n),
      0n,
    );
    if (marketWeightSum <= 0n) return targetAmountsAssets;
    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const weightBips = targetWeightsBips.get(marketId) ?? 0n;
      const targetAssets = (marketBudgetAssets * weightBips) / marketWeightSum;
      targetAmountsAssets.set(marketId, targetAssets);
      assignedAssets += targetAssets;
    }

    let remainder = marketBudgetAssets - assignedAssets;
    if (remainder <= 0n) return targetAmountsAssets;

    const recipientMarketIds = markets
      .map((market) => market.id.toLowerCase())
      .filter((marketId) => (targetWeightsBips.get(marketId) ?? 0n) > 0n);

    for (const marketId of recipientMarketIds) {
      if (remainder <= 0n) break;
      const current = targetAmountsAssets.get(marketId) ?? 0n;
      targetAmountsAssets.set(marketId, current + 1n);
      remainder -= 1n;
    }

    return targetAmountsAssets;
  }

  private shouldRebalance(
    markets: MarketV1Data[],
    totalAllocatableAssets: bigint,
    targetAmountsAssets: Map<string, bigint>,
  ): boolean {
    for (const market of markets) {
      const marketId = market.id.toLowerCase();
      const currentAssets = market.vaultAssets;
      const targetAssets = targetAmountsAssets.get(marketId) ?? 0n;

      const deltaAssets =
        currentAssets > targetAssets ? currentAssets - targetAssets : targetAssets - currentAssets;

      if (deltaAssets <= 0n) continue;

      const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
      if (deltaBips >= REBALANCE_THRESHOLD_BIPS) {
        return true;
      }
    }

    return false;
  }

  private meetsMinDeltaBips(deltaAssets: bigint, totalAllocatableAssets: bigint): boolean {
    if (deltaAssets <= 0n || totalAllocatableAssets <= 0n) return false;

    const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
    return deltaBips >= MIN_DELTA_BIPS;
  }

  private marketWeightCapBips(marketId: string): bigint {
    return MARKET_WEIGHT_CAPS_BIPS[marketId.toLowerCase()] ?? DEFAULT_MARKET_WEIGHT_CAP_BIPS;
  }
}
