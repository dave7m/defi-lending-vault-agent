import type { Address, Hex } from "viem";

import type { VaultV2Data } from "../../utils/types.js";

import { CanonicalFixtureSchema, type CanonicalFixture } from "./canonicalTypes.js";

const DEFAULT_VAULT_ADDRESS = "0x1111111111111111111111111111111111111111" as const;
const DEFAULT_ADAPTER_ADDRESS = "0x2222222222222222222222222222222222222222" as const;
const ZERO_BIGINT = 0n;

function toBigInt(value: string): bigint {
  return BigInt(value);
}

export function parseCanonicalFixture(input: unknown): CanonicalFixture {
  return CanonicalFixtureSchema.parse(input);
}

export function mapCanonicalFixtureToVaultData(input: unknown): VaultV2Data {
  const fixture = parseCanonicalFixture(input);
  const totalAssets = toBigInt(fixture.totalAssets);
  const markets = fixture.markets.map((market) => {
    const currentAssets = toBigInt(fixture.perMarketCurrentAssets[market.marketId] ?? "0");
    const caps = market.caps ?? fixture.marketDefaults?.caps;

    if (!caps) {
      throw new Error(`Missing cap assumptions for market ${market.marketId}`);
    }

    return {
      chainId: fixture.chainId,
      id: market.marketId as Hex,
      params: {
        loanToken: market.params.loanToken as Address,
        collateralToken: market.params.collateralToken as Address,
        oracle: market.params.oracle as Address,
        irm: market.params.irm as Address,
        lltv: toBigInt(market.params.lltv),
      },
      state: {
        totalSupplyAssets: toBigInt(market.totalSupplyAssets),
        totalSupplyShares: ZERO_BIGINT,
        totalBorrowAssets: toBigInt(market.totalBorrowAssets),
        totalBorrowShares: ZERO_BIGINT,
        lastUpdate: BigInt(fixture.timestamp ?? 0),
        fee: ZERO_BIGINT,
      },
      caps: {
        absolute: toBigInt(caps.absolute),
        relative: toBigInt(caps.relative),
      },
      vaultAssets: currentAssets,
      rateAtTarget: ZERO_BIGINT,
      // Milestone 1 fixture adapter enriches the market with deterministic APY/utilization inputs
      // so the rule-based strategy does not depend on live-only rateAtTarget data.
      supplyApyBips: market.supplyApyBips,
      borrowApyBips: market.borrowApyBips,
      utilizationBips: market.utilizationBips,
    };
  });

  const investedAssets = markets.reduce((sum, market) => sum + market.vaultAssets, ZERO_BIGINT);
  if (investedAssets > totalAssets) {
    throw new Error("Fixture perMarketCurrentAssets exceed totalAssets");
  }

  return {
    vaultAddress: (fixture.vaultAddress ?? DEFAULT_VAULT_ADDRESS) as Address,
    totalAssets,
    idleAssets: totalAssets - investedAssets,
    marketsV1Data: {
      adapterAddress: (fixture.marketDefaults?.adapterAddress ?? DEFAULT_ADAPTER_ADDRESS) as Address,
      markets,
    },
  };
}
