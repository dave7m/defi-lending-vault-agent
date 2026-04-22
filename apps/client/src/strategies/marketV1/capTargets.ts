import { min, wMulDown } from "../../utils/maths";
import { MarketV1Data } from "../../utils/types";

export function clampTargetAmountsToVaultCaps(
  markets: MarketV1Data[],
  totalAllocatableAssets: bigint,
  marketBudgetAssets: bigint,
  desiredTargetAmounts: Map<string, bigint>,
): Map<string, bigint> {
  const clampedTargetAmounts = new Map<string, bigint>();
  let assignedAssets = 0n;

  for (const market of markets) {
    const marketId = market.id.toLowerCase();
    const desiredTargetAssets = desiredTargetAmounts.get(marketId) ?? 0n;
    const effectiveMarketMaxAssets = getEffectiveMarketMaxAssets(market, totalAllocatableAssets);
    const cappedTargetAssets = min(desiredTargetAssets, effectiveMarketMaxAssets);

    clampedTargetAmounts.set(marketId, cappedTargetAssets);
    assignedAssets += cappedTargetAssets;
  }

  let remainingAssets = marketBudgetAssets - assignedAssets;
  if (remainingAssets <= 0n) return clampedTargetAmounts;

  const redistributionOrder = [...markets].sort((left, right) => {
    const leftTarget = desiredTargetAmounts.get(left.id.toLowerCase()) ?? 0n;
    const rightTarget = desiredTargetAmounts.get(right.id.toLowerCase()) ?? 0n;
    if (leftTarget === rightTarget) {
      return left.id.toLowerCase().localeCompare(right.id.toLowerCase());
    }
    return rightTarget > leftTarget ? 1 : -1;
  });

  for (const market of redistributionOrder) {
    if (remainingAssets <= 0n) break;

    const marketId = market.id.toLowerCase();
    const currentTargetAssets = clampedTargetAmounts.get(marketId) ?? 0n;
    const effectiveMarketMaxAssets = getEffectiveMarketMaxAssets(market, totalAllocatableAssets);

    if (currentTargetAssets >= effectiveMarketMaxAssets) continue;

    const headroom = effectiveMarketMaxAssets - currentTargetAssets;
    const increment = min(headroom, remainingAssets);
    clampedTargetAmounts.set(marketId, currentTargetAssets + increment);
    remainingAssets -= increment;
  }

  return clampedTargetAmounts;
}

export function getEffectiveMarketMaxAssets(
  market: MarketV1Data,
  totalAllocatableAssets: bigint,
): bigint {
  const candidateCaps: bigint[] = [];

  if (market.caps.absolute > 0n) {
    candidateCaps.push(market.caps.absolute);
  }

  if (market.caps.relative > 0n) {
    candidateCaps.push(wMulDown(totalAllocatableAssets, market.caps.relative));
  }

  if (candidateCaps.length === 0) {
    return 0n;
  }

  return candidateCaps.reduce((currentMin, candidate) => min(currentMin, candidate));
}
