import { rateToApy } from "../../../utils/maths";
import { MarketV1Data, ReallocationAction, VaultV2Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

type RuleBasedMode = "apyChasing" | "apyTvl";

const BIPS_DENOMINATOR = 10_000n;
const MIN_DELTA_BIPS = 10n;
const REBALANCE_THRESHOLD_BIPS = 50n;

export class RuleBasedStrategy implements Strategy {
  constructor(private readonly mode: RuleBasedMode) {}

  findReallocation(vaultData: VaultV2Data) {
    const markets = vaultData.marketsV1Data.markets;
    if (markets.length === 0) return null;

    const totalAllocatedAssets = markets.reduce((sum, market) => sum + market.vaultAssets, 0n);
    const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;
    if (totalAllocatableAssets <= 0n) return null;

    const targetWeightsBips = this.buildTargetWeightsBips(markets);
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

  private buildTargetWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
    switch (this.mode) {
      case "apyChasing":
        return this.buildApyChasingWeightsBips(markets);
      case "apyTvl":
        return this.buildScoreBasedWeightsBips(markets, (market) =>
          this.computeApyTvlScore(market),
        );
      default:
        return this.buildEqualFallbackWeightsBips(markets);
    }
  }

  private buildApyChasingWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
    const orderedMarketIds = markets.map((market) => market.id.toLowerCase());
    const weights = new Map<string, bigint>(orderedMarketIds.map((marketId) => [marketId, 0n]));
    const bestMarket = [...markets].sort((left, right) => {
      const apyDelta = this.getSupplyApyDecimal(right) - this.getSupplyApyDecimal(left);
      if (apyDelta !== 0) return apyDelta;

      const utilizationDelta = this.getUtilizationDecimal(left) - this.getUtilizationDecimal(right);
      if (utilizationDelta !== 0) return utilizationDelta;

      return left.id.toLowerCase().localeCompare(right.id.toLowerCase());
    })[0];

    if (bestMarket) {
      weights.set(bestMarket.id.toLowerCase(), BIPS_DENOMINATOR);
    }

    return weights;
  }

  private buildScoreBasedWeightsBips(
    markets: MarketV1Data[],
    scoreFn: (market: MarketV1Data) => number,
  ): Map<string, bigint> {
    const orderedMarketIds = markets.map((market) => market.id.toLowerCase());
    const scores = new Map<string, number>();

    for (const market of markets) {
      scores.set(market.id.toLowerCase(), Math.max(scoreFn(market), 0));
    }

    const totalScore = [...scores.values()].reduce((sum, score) => sum + score, 0);
    if (!(totalScore > 0)) {
      return this.buildEqualFallbackWeightsBips(markets);
    }

    const weights = new Map<string, bigint>();
    let assigned = 0n;

    for (const [index, marketId] of orderedMarketIds.entries()) {
      const score = scores.get(marketId) ?? 0;
      const weight =
        index === orderedMarketIds.length - 1
          ? BIPS_DENOMINATOR - assigned
          : BigInt(Math.floor((Number(BIPS_DENOMINATOR) * score) / totalScore));
      weights.set(marketId, weight);
      assigned += weight;
    }

    return weights;
  }

  private buildEqualFallbackWeightsBips(markets: MarketV1Data[]): Map<string, bigint> {
    const orderedMarketIds = markets.map((market) => market.id.toLowerCase());
    const weights = new Map<string, bigint>();
    const count = BigInt(orderedMarketIds.length);
    const baseWeight = BIPS_DENOMINATOR / count;
    let assigned = 0n;

    for (const [index, marketId] of orderedMarketIds.entries()) {
      const weight =
        index === orderedMarketIds.length - 1 ? BIPS_DENOMINATOR - assigned : baseWeight;
      weights.set(marketId, weight);
      assigned += weight;
    }

    return weights;
  }

  private computeApyTvlScore(market: MarketV1Data): number {
    const apy = this.getSupplyApyDecimal(market);
    const tvl = this.getLog10TotalSupply(market);
    const alpha = 0.05;

    // APY is the primary signal. TVL only provides a mild, slow-growing
    // stability/liquidity bonus via log10(TVL + 1), so larger markets get a
    // modest boost without overwhelming yield differences.
    return apy * (1 + alpha * tvl);
  }

  private getSupplyApyDecimal(market: MarketV1Data): number {
    const maybeSupplyApyBips = (market as MarketV1Data & { supplyApyBips?: number }).supplyApyBips;
    if (typeof maybeSupplyApyBips === "number" && Number.isFinite(maybeSupplyApyBips)) {
      return Math.max(maybeSupplyApyBips, 0) / 10_000;
    }

    const maybeSupplyApy = (market as MarketV1Data & { supplyApy?: number }).supplyApy;
    if (typeof maybeSupplyApy === "number" && Number.isFinite(maybeSupplyApy)) {
      return Math.max(maybeSupplyApy, 0);
    }

    const maybeRateAtTarget = market.rateAtTarget;
    if (maybeRateAtTarget > 0n) {
      return this.bigintWadToDecimal(rateToApy(maybeRateAtTarget));
    }

    return 0;
  }

  private getUtilizationDecimal(market: MarketV1Data): number {
    const maybeUtilizationBips = (market as MarketV1Data & { utilizationBips?: number })
      .utilizationBips;
    if (typeof maybeUtilizationBips === "number" && Number.isFinite(maybeUtilizationBips)) {
      return Math.max(maybeUtilizationBips, 0) / 10_000;
    }

    const totalSupplyAssets = market.state.totalSupplyAssets;
    if (totalSupplyAssets <= 0n) return 0;

    return Number(market.state.totalBorrowAssets) / Number(totalSupplyAssets);
  }

  private getLog10TotalSupply(market: MarketV1Data): number {
    const totalSupplyAssets = market.state.totalSupplyAssets;
    if (totalSupplyAssets <= 0n) return 0;

    return Math.log10(Number(totalSupplyAssets) + 1);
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
      if (deltaBips >= REBALANCE_THRESHOLD_BIPS) return true;
    }

    return false;
  }

  private meetsMinDeltaBips(deltaAssets: bigint, totalAllocatableAssets: bigint): boolean {
    if (deltaAssets <= 0n || totalAllocatableAssets <= 0n) return false;

    const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
    return deltaBips >= MIN_DELTA_BIPS;
  }

  private bigintWadToDecimal(value: bigint): number {
    return Number(value) / 1e18;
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
