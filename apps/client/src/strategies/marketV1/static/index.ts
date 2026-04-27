import { MarketV1Data, ReallocationAction, VaultV2Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

type StaticMode = "equal" | "tvlWeighted";

const BIPS_DENOMINATOR = 10_000n;
const MIN_DELTA_BIPS = 10n;
const REBALANCE_THRESHOLD_BIPS = 50n;

export class StaticStrategy implements Strategy {
  constructor(private readonly mode: StaticMode) {}

  findReallocation(vaultData: VaultV2Data) {
    const markets = vaultData.marketsV1Data.markets;
    if (markets.length === 0) return null;

    const totalAllocatedAssets = markets.reduce((sum, market) => sum + market.vaultAssets, 0n);
    const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;
    if (totalAllocatableAssets <= 0n) return null;

    const targetWeightsBips =
      this.mode === "equal"
        ? this.buildEqualTargetWeightsBips(markets)
        : this.buildTvlWeightedTargetWeightsBips(markets);
    const targetAmountsAssets = this.computeTargetAmountsAssets(
      markets,
      totalAllocatableAssets,
      targetWeightsBips,
    );

    if (!this.shouldRebalance(markets, totalAllocatableAssets, targetAmountsAssets)) return null;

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

    const boundedAllocations = this.boundAllocationsToAvailableIdle(
      vaultData.idleAssets,
      deallocations,
      allocations,
    );

    if (boundedAllocations.length === 0 && deallocations.length === 0) return null;
    return { allocations: boundedAllocations, deallocations };
  }

  private buildEqualTargetWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
    const marketIds = markets.map((market) => market.id.toLowerCase());
    const baseWeights = new Map<string, bigint>();
    const count = BigInt(marketIds.length);
    const baseWeight = BIPS_DENOMINATOR / count;
    let assigned = 0n;

    for (const [index, marketId] of marketIds.entries()) {
      const weight = index === marketIds.length - 1 ? BIPS_DENOMINATOR - assigned : baseWeight;
      baseWeights.set(marketId, weight);
      assigned += weight;
    }

    return baseWeights;
  }

  private buildTvlWeightedTargetWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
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
          ? BIPS_DENOMINATOR - assigned
          : (BIPS_DENOMINATOR * market.state.totalSupplyAssets) / totalTvl;
      baseWeights.set(marketId, weight);
      assigned += weight;
    }

    return baseWeights;
  }

  private computeTargetAmountsAssets(
    markets: MarketV1Data[],
    totalAllocatableAssets: bigint,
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
      const targetAssets = (totalAllocatableAssets * weightBips) / marketWeightSum;
      targetAmountsAssets.set(marketId, targetAssets);
      assignedAssets += targetAssets;
    }

    let remainder = totalAllocatableAssets - assignedAssets;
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

  private boundAllocationsToAvailableIdle(
    idleAssets: bigint,
    deallocations: ReallocationAction[],
    allocations: ReallocationAction[],
  ): ReallocationAction[] {
    let remainingIdle = idleAssets + deallocations.reduce((sum, action) => sum + action.assets, 0n);
    const boundedAllocations: ReallocationAction[] = [];

    for (const allocation of allocations) {
      if (remainingIdle <= 0n) break;
      const assets = allocation.assets <= remainingIdle ? allocation.assets : remainingIdle;
      if (assets > 0n) {
        boundedAllocations.push({ ...allocation, assets });
        remainingIdle -= assets;
      }
    }

    return boundedAllocations;
  }
}
