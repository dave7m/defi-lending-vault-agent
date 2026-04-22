import {
  decodeAbiParameters,
  encodeFunctionData,
  Hex,
  parseAbiParameters,
  type Account,
  type Address,
  type Chain,
  type Client,
  type Transport,
} from "viem";
import { estimateGas, writeContract } from "viem/actions";

import { vaultV2Abi } from "../abis/VaultV2.js";

import { Strategy } from "./strategies/strategy.js";
import { fetchVaultData } from "./utils/fetchers.js";
import { Reallocation, ReallocationAction, VaultV2Data } from "./utils/types.js";

export class ReallocationBot {
  private client: Client<Transport, Chain, Account>;
  private vaultWhitelist: Address[];
  private strategy: Strategy;
  constructor(
    client: Client<Transport, Chain, Account>,
    vaultWhitelist: Address[],
    strategy: Strategy,
  ) {
    this.client = client;
    this.vaultWhitelist = vaultWhitelist;
    this.strategy = strategy;
  }

  async run() {
    const { client } = this;
    let vaultsData: VaultV2Data[] = [];
    try {
      vaultsData = await Promise.all(
        this.vaultWhitelist.map(async (vaultAddress) => fetchVaultData(vaultAddress, client)),
      );
    } catch (error) {
      console.error("Error fetching vaults data", error);
      return;
    }
    console.log(vaultsData);
    console.log(vaultsData.map((d) => d.marketsV1Data.markets));

    await Promise.all(
      vaultsData.map(async (vaultData) => {
        const reallocation = await this.strategy.findReallocation(vaultData);

        if (!reallocation) return;

        try {
          /// TX SIMULATION

          const populatedTx = {
            to: vaultData.vaultAddress,
            data: encodeFunctionData({
              abi: vaultV2Abi,
              functionName: "multicall",
              args: [this.encodeReallocation(reallocation)],
            }),
            value: 0n,
          };

          await estimateGas(client, populatedTx);

          // TX EXECUTION
          this.logReallocationPlan(vaultData, reallocation);

          // await writeContract(client, {
          //   address: vaultData.vaultAddress,
          //   abi: vaultV2Abi,
          //   functionName: "multicall",
          //   args: [this.encodeReallocation(reallocation)],
          // });

          console.log(`Reallocated on ${vaultData.vaultAddress}`);
        } catch (error) {
          console.log(`Failed to reallocate on ${vaultData.vaultAddress}`);
          console.error("reallocation error", error);
        }
      }),
    );
  }

  private encodeReallocation(reallocation: Reallocation): Hex[] {
    return [
      ...reallocation.deallocations.map(this.encodeDeallocation),
      ...reallocation.allocations.map(this.encodeAllocation),
    ];
  }

  private encodeAllocation(allocation: ReallocationAction): Hex {
    return encodeFunctionData({
      abi: vaultV2Abi,
      functionName: "allocate",
      args: [allocation.adapterAddress, allocation.data, allocation.assets],
    });
  }

  private encodeDeallocation(deallocation: ReallocationAction): Hex {
    return encodeFunctionData({
      abi: vaultV2Abi,
      functionName: "deallocate",
      args: [deallocation.adapterAddress, deallocation.data, deallocation.assets],
    });
  }

  private logReallocationPlan(vaultData: VaultV2Data, reallocation: Reallocation) {
    const marketById = new Map(
      vaultData.marketsV1Data.markets.map((market) => [market.id.toLowerCase(), market]),
    );
    const oldBalances = new Map(
      vaultData.marketsV1Data.markets.map((market) => [
        market.id.toLowerCase(),
        market.vaultAssets,
      ]),
    );
    const newBalances = new Map(oldBalances);

    let idleAssets = vaultData.idleAssets;

    console.log(`Reallocation plan for vault ${vaultData.vaultAddress}`);

    for (const deallocation of reallocation.deallocations) {
      const marketInfo = this.resolveMarketInfo(marketById, deallocation.data);
      const marketKey = marketInfo.marketId.toLowerCase();
      const oldBalance = newBalances.get(marketKey) ?? 0n;
      const updatedBalance = oldBalance - deallocation.assets;
      newBalances.set(marketKey, updatedBalance);

      idleAssets += deallocation.assets;

      console.log(
        `deallocating ${deallocation.assets.toString()} from market ${marketInfo.marketId}, ${marketInfo.marketName}, old balance: ${oldBalance.toString()}, new balance: ${updatedBalance.toString()}`,
      );
    }

    for (const allocation of reallocation.allocations) {
      const marketInfo = this.resolveMarketInfo(marketById, allocation.data);
      const marketKey = marketInfo.marketId.toLowerCase();
      const oldBalance = newBalances.get(marketKey) ?? 0n;
      const updatedBalance = oldBalance + allocation.assets;
      newBalances.set(marketKey, updatedBalance);

      idleAssets -= allocation.assets;

      console.log(
        `allocating ${allocation.assets.toString()} to market ${marketInfo.marketId}, ${marketInfo.marketName}, old balance: ${oldBalance.toString()}, new balance: ${updatedBalance.toString()}`,
      );
    }

    const totalAllocated = [...newBalances.values()].reduce((sum, value) => sum + value, 0n);
    const reconstructedTotal = totalAllocated + idleAssets;
    const reconciliationDelta = reconstructedTotal - vaultData.totalAssets;

    console.log(`idle after reallocation: ${idleAssets.toString()}`);
    console.log(`allocated after reallocation: ${totalAllocated.toString()}`);
    console.log(`reconstructed total after reallocation: ${reconstructedTotal.toString()}`);
    console.log(`reconciliation delta vs vault totalAssets: ${reconciliationDelta.toString()}`);
  }

  private resolveMarketInfo(
    marketById: Map<string, VaultV2Data["marketsV1Data"]["markets"][number]>,
    data: Hex,
  ): { marketId: string; marketName: string } {
    const decoded = decodeAbiParameters(
      parseAbiParameters("address,address,address,address,uint256"),
      data,
    );
    const [loanToken, collateralToken, oracle, irm, lltv] = decoded;

    const market = [...marketById.values()].find((candidate) => {
      return (
        candidate.params.loanToken.toLowerCase() === loanToken.toLowerCase() &&
        candidate.params.collateralToken.toLowerCase() === collateralToken.toLowerCase() &&
        candidate.params.oracle.toLowerCase() === oracle.toLowerCase() &&
        candidate.params.irm.toLowerCase() === irm.toLowerCase() &&
        candidate.params.lltv === lltv
      );
    });

    if (!market) {
      return {
        marketId: "unknown",
        marketName: `${loanToken}/${collateralToken}`,
      };
    }

    return {
      marketId: market.id,
      marketName: `${market.params.loanToken}/${market.params.collateralToken}`,
    };
  }
}
