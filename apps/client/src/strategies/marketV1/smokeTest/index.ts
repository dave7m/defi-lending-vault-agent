import { zeroAddress, type Address } from "viem";

import { min } from "../../../utils/maths";
import { VaultV2Data, MarketAllocation, MarketV1Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

const USDC_DECIMALS = 6n;
const STEP_ASSETS = 500_000n; // 0.5 USDC

export class SmokeTestReallocate implements Strategy {
  findReallocation(vaultData: VaultV2Data) {
    const markets = vaultData.marketsV1Data.markets.filter(
      (m) => m.params.collateralToken !== zeroAddress,
    );

    // Need at least 2 markets configured
    if (markets.length < 2) return;

    // Source: largest current allocation
    const source: MarketV1Data = [...markets].sort((a, b) =>
      Number(b.vaultAssets - a.vaultAssets),
    )[0]!;
    if (source.vaultAssets === 0n) return;

    // Destination: a different market with room (cap) and currently zero allocation
    const dest = markets.find(
      (m) =>
        m.id !== source.id &&
        m.vaultAssets === 0n &&
        m.caps.absolute > 0n &&
        m.caps.absolute > m.vaultAssets,
    );
    if (!dest) return;

    // withdrawable: never withdraw more than you have in the source
    const withdrawable = source.vaultAssets;

    // depositable: never deposit more than dest remaining absolute cap
    const depositable = dest.caps.absolute - dest.vaultAssets;

    const amount = min(STEP_ASSETS, min(withdrawable, depositable));
    if (amount === 0n) return;

    const deallocations: MarketAllocation[] = [{ marketParams: source.params, assets: amount }];
    const allocations: MarketAllocation[] = [{ marketParams: dest.params, assets: amount }];

    return {
      allocations: allocations.map((a) => ({
        adapterAddress: vaultData.marketsV1Data.adapterAddress,
        data: encodeMarketParamsV1(a.marketParams),
        assets: a.assets,
      })),
      deallocations: deallocations.map((d) => ({
        adapterAddress: vaultData.marketsV1Data.adapterAddress,
        data: encodeMarketParamsV1(d.marketParams),
        assets: d.assets,
      })),
    };
  }
}
