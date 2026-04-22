import type { Reallocation, VaultV2Data } from "../../utils/types.js";
import { encodeMarketParamsV1 } from "../marketV1/utils.js";

import { IDLE_KEY, CanonicalStrategyOutputSchema, type CanonicalStrategyOutput } from "./canonicalTypes.js";

const BIPS_DENOMINATOR = 10_000;

function computeWeightsFromBalances(
  totalAssets: bigint,
  idleAssets: bigint,
  balances: Map<string, bigint>,
): Record<string, number> {
  if (totalAssets <= 0n) {
    return {
      ...Object.fromEntries([...balances.keys()].map((marketId) => [marketId, 0])),
      [IDLE_KEY]: BIPS_DENOMINATOR,
    };
  }

  const weights: Record<string, number> = {};
  let assigned = 0;
  const orderedMarketIds = [...balances.keys()].sort();

  for (const marketId of orderedMarketIds) {
    const assets = balances.get(marketId) ?? 0n;
    const weight = Number((assets * BigInt(BIPS_DENOMINATOR)) / totalAssets);
    weights[marketId] = weight;
    assigned += weight;
  }

  const idleWeight = Number((idleAssets * BigInt(BIPS_DENOMINATOR)) / totalAssets);
  assigned += idleWeight;
  weights[IDLE_KEY] = idleWeight + Math.max(BIPS_DENOMINATOR - assigned, 0);

  return weights;
}

export function reallocationToCanonicalOutput(
  strategyName: string,
  vaultData: VaultV2Data,
  reallocation: Reallocation | null | undefined,
): CanonicalStrategyOutput {
  const balances = new Map(
    vaultData.marketsV1Data.markets.map((market) => [market.id.toLowerCase(), market.vaultAssets]),
  );
  let idleAssets = vaultData.idleAssets;

  if (reallocation) {
    for (const deallocation of reallocation.deallocations) {
      const marketId = findMarketIdByData(vaultData, deallocation.data);
      const current = balances.get(marketId) ?? 0n;
      balances.set(marketId, current - deallocation.assets);
      idleAssets += deallocation.assets;
    }

    for (const allocation of reallocation.allocations) {
      const marketId = findMarketIdByData(vaultData, allocation.data);
      const current = balances.get(marketId) ?? 0n;
      balances.set(marketId, current + allocation.assets);
      idleAssets -= allocation.assets;
    }
  }

  const output = {
    strategyName,
    targetWeightsBips: computeWeightsFromBalances(vaultData.totalAssets, idleAssets, balances),
  };
  return CanonicalStrategyOutputSchema.parse(output);
}

function findMarketIdByData(vaultData: VaultV2Data, encodedData: `0x${string}`): string {
  for (const market of vaultData.marketsV1Data.markets) {
    if (encodeMarketParamsV1(market.params).toLowerCase() === encodedData.toLowerCase()) {
      return market.id.toLowerCase();
    }
  }

  throw new Error("Unable to map reallocation action back to canonical market id");
}
