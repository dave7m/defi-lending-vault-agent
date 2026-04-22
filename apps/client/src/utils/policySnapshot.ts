import { Snapshot, SnapshotSchema } from "./policySchemas";
import { VaultV2Data } from "./types";

function utilizationBipsFromMarketState(
  totalSupplyAssets: bigint,
  totalBorrowAssets: bigint,
): number {
  if (totalSupplyAssets <= 0n) return 0;
  return Number((totalBorrowAssets * 10_000n) / totalSupplyAssets);
}

export function buildPolicySnapshot(vaultData: VaultV2Data, gasPriceWei: string): Snapshot {
  const chainId = vaultData.marketsV1Data.markets[0]?.chainId ?? 0;

  const perMarketCurrentAssets = Object.fromEntries(
    vaultData.marketsV1Data.markets.map((market) => [market.id, market.vaultAssets.toString()]),
  );

  const snapshot = {
    chainId,
    vaultAddress: vaultData.vaultAddress,
    timestamp: Math.floor(Date.now() / 1000),
    gasPriceWei,
    ...(vaultData.assetDecimals !== undefined ? { assetDecimals: vaultData.assetDecimals } : {}),
    totalAssets: vaultData.totalAssets.toString(),
    perMarketCurrentAssets,
    markets: vaultData.marketsV1Data.markets.map((market) => ({
      marketId: market.id,
      supplyApyBips: requireApyBips(market, "supplyApyBips"),
      borrowApyBips: requireApyBips(market, "borrowApyBips"),
      utilizationBips:
        market.utilizationBips ??
        utilizationBipsFromMarketState(
          market.state.totalSupplyAssets,
          market.state.totalBorrowAssets,
        ),
      totalSupplyAssets: market.state.totalSupplyAssets.toString(),
      totalBorrowAssets: market.state.totalBorrowAssets.toString(),
      vaultAllocationAssets: market.vaultAssets.toString(),
    })),
  };

  return SnapshotSchema.parse(snapshot);
}

function requireApyBips(
  market: VaultV2Data["marketsV1Data"]["markets"][number],
  field: "supplyApyBips" | "borrowApyBips",
): number {
  const value = market[field];
  if (typeof value === "number" && Number.isFinite(value)) {
    return value;
  }

  throw new Error(`Missing live ${field} for market ${market.id}`);
}
