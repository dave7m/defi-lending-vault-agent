import { describe, expect, it } from "vitest";

import { buildPolicySnapshot } from "../../../src/utils/policySnapshot.js";
import type { VaultV2Data } from "../../../src/utils/types.js";

const MARKET_A_ID = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" as const;
const MARKET_B_ID = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" as const;

function createTestVaultData(): VaultV2Data {
  return {
    vaultAddress: "0x1111111111111111111111111111111111111111",
    totalAssets: 1_000_000n,
    idleAssets: 0n,
    marketsV1Data: {
      adapterAddress: "0x2222222222222222222222222222222222222222",
      markets: [
        {
          chainId: 1,
          id: MARKET_A_ID,
          params: {
            loanToken: "0x3333333333333333333333333333333333333333",
            collateralToken: "0x4444444444444444444444444444444444444444",
            irm: "0x5555555555555555555555555555555555555555",
            oracle: "0x6666666666666666666666666666666666666666",
            lltv: 0n,
          },
          state: {
            totalSupplyAssets: 600_000n,
            totalSupplyShares: 0n,
            totalBorrowAssets: 300_000n,
            totalBorrowShares: 0n,
            lastUpdate: 0n,
            fee: 0n,
          },
          caps: { absolute: 1_000_000n, relative: 10n ** 18n },
          vaultAssets: 500_000n,
          rateAtTarget: 0n,
          supplyApyBips: 320,
          borrowApyBips: 410,
          utilizationBips: 5000,
        },
        {
          chainId: 1,
          id: MARKET_B_ID,
          params: {
            loanToken: "0x7777777777777777777777777777777777777777",
            collateralToken: "0x8888888888888888888888888888888888888888",
            irm: "0x9999999999999999999999999999999999999999",
            oracle: "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            lltv: 0n,
          },
          state: {
            totalSupplyAssets: 400_000n,
            totalSupplyShares: 0n,
            totalBorrowAssets: 200_000n,
            totalBorrowShares: 0n,
            lastUpdate: 0n,
            fee: 0n,
          },
          caps: { absolute: 1_000_000n, relative: 10n ** 18n },
          vaultAssets: 500_000n,
          rateAtTarget: 0n,
          supplyApyBips: 280,
          borrowApyBips: 360,
          utilizationBips: 5000,
        },
      ],
    },
  };
}

describe("buildPolicySnapshot", () => {
  it("serializes live APY and utilization features from vault market data", () => {
    const snapshot = buildPolicySnapshot(createTestVaultData(), "123");

    expect(snapshot.gasPriceWei).toBe("123");
    expect(snapshot.markets).toEqual([
      expect.objectContaining({
        marketId: MARKET_A_ID,
        supplyApyBips: 320,
        borrowApyBips: 410,
        utilizationBips: 5000,
      }),
      expect.objectContaining({
        marketId: MARKET_B_ID,
        supplyApyBips: 280,
        borrowApyBips: 360,
        utilizationBips: 5000,
      }),
    ]);
  });

  it("fails explicitly when live APY features are unavailable", () => {
    const vaultData = createTestVaultData();
    delete vaultData.marketsV1Data.markets[0]?.supplyApyBips;

    expect(() => buildPolicySnapshot(vaultData, "0")).toThrow(/Missing live supplyApyBips/);
  });
});
