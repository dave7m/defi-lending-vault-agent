import { SnapshotSchema, type Snapshot } from "../utils/policySchemas.js";

import type { HistoricalDataset } from "./buildHistoricalDataset.js";
import { MORPHO_CHAIN_ID, MORPHO_MARKET_IDS } from "./marketIds.js";

export interface VaultAllocationState {
  marketId: string;
  assets: string;
  timestamp: number;
}

export interface SnapshotBuildInput {
  dataset: HistoricalDataset;
  vaultAddress: string;
  currentTotalAssets: string;
  currentAllocations: Record<string, string>;
  allocationHistory: VaultAllocationState[];
  gasPriceWei?: string;
  assetDecimals?: number;
}

export function buildHistoricalSnapshots({
  dataset,
  vaultAddress,
  currentTotalAssets,
  currentAllocations,
  allocationHistory,
  gasPriceWei = "0",
  assetDecimals,
}: SnapshotBuildInput): Snapshot[] {
  const sortedAllocationHistory = [...allocationHistory].sort(
    (left, right) => left.timestamp - right.timestamp,
  );
  const allocationState = new Map<string, string>(
    MORPHO_MARKET_IDS.map((marketId) => [marketId, currentAllocations[marketId] ?? "0"]),
  );

  let historyIndex = 0;

  return dataset.rows.map((row) => {
    while (
      historyIndex < sortedAllocationHistory.length &&
      sortedAllocationHistory[historyIndex] != null &&
      sortedAllocationHistory[historyIndex]!.timestamp <= row.timestamp
    ) {
      const entry = sortedAllocationHistory[historyIndex]!;
      allocationState.set(entry.marketId, entry.assets);
      historyIndex += 1;
    }

    const perMarketCurrentAssets = Object.fromEntries(
      MORPHO_MARKET_IDS.map((marketId) => [marketId, allocationState.get(marketId) ?? "0"]),
    );

    const totalAssets = sumBigIntStrings(Object.values(perMarketCurrentAssets), currentTotalAssets);
    const snapshotGasPriceWei = row.gas?.gasPriceWeiP50 ?? gasPriceWei ?? "0";

    return SnapshotSchema.parse({
      chainId: MORPHO_CHAIN_ID,
      vaultAddress,
      timestamp: row.timestamp,
      gasPriceWei: snapshotGasPriceWei,
      ...(assetDecimals == null ? {} : { assetDecimals }),
      totalAssets,
      perMarketCurrentAssets,
      markets: MORPHO_MARKET_IDS.map((marketId) => {
        const marketRow = row.markets[marketId];

        return {
          marketId,
          supplyApyBips: marketRow?.supplyApyBips ?? 0,
          borrowApyBips: marketRow?.borrowApyBips ?? 0,
          utilizationBips: marketRow?.utilizationBips ?? 0,
          totalSupplyAssets: marketRow?.totalSupplyAssets ?? "0",
          totalBorrowAssets: marketRow?.totalBorrowAssets ?? "0",
          vaultAllocationAssets: perMarketCurrentAssets[marketId] ?? "0",
        };
      }),
    });
  });
}

function sumBigIntStrings(values: string[], fallback: string): string {
  const total = values.reduce((sum, value) => sum + BigInt(value), 0n);

  if (total > 0n) {
    return total.toString();
  }

  return fallback;
}
