import { policyUrl } from "@vault-v2-reallocation-bot/config";
import type { Account, Chain, Client, Transport } from "viem";
import { getGasPrice } from "viem/actions";

import { Plan, PlanSchema, Snapshot } from "../../../utils/policySchemas";
import { buildPolicySnapshot } from "../../../utils/policySnapshot";
import { MarketV1Data, ReallocationAction, VaultV2Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

const IDLE = "0xidle";
const POLICY_TIMEOUT_MS = 5_000;
// BIPS = basis points. 1 basis point is 0.01%. Thus, 100% = 10_000 bips
const BIPS_DENOMINATOR = 10_000n;
// MIN_DELTA_BIPS determines how many bips a reallocation must have at minimum. 0 means the filter
// is disabled
const MIN_DELTA_BIPS = 0n;

export class PythonAgentStrategy implements Strategy {
  constructor(private readonly client: Client<Transport, Chain>) {}

  async findReallocation(vaultData: VaultV2Data) {
    try {
      // build snapshot of current vault data
      let gasPriceWei: string;

      try {
        const gasPrice = await getGasPrice(this.client);
        gasPriceWei = gasPrice.toString();
      } catch {
        gasPriceWei = "0";
      }

      const snapshot = buildPolicySnapshot(vaultData, gasPriceWei);
      // fetch execution plan
      const plan: Plan = await this.fetchPlan(snapshot);

      // verify plan
      const vaultMarketIds = new Set(
        vaultData.marketsV1Data.markets.map((m) => m.id.toLowerCase()),
      );
      vaultData.marketsV1Data.markets.map((m) => m.rateAtTarget)
      const planMarketIds = Object.keys(plan.targetWeightsBips).map((s) => s.toLowerCase());
      for (const id of planMarketIds.filter((id) => id !== IDLE)) {
        if (!vaultMarketIds.has(id)) {
          return null;
        }
      }
      // targetWeightsBips are the weights per market
      const targetWeightsBips: Record<string, number> = Object.fromEntries(
        Object.entries(plan.targetWeightsBips).map(([marketId, weightBips]) => [
          marketId.toLowerCase(),
          weightBips,
        ]),
      );
      if (Object.keys(targetWeightsBips).length === 0) return null;
      // bips must be fully distributed among idle and markets
      if (
        Object.values(targetWeightsBips).reduce((sum, current) => sum + current, 0) !=
        Number(BIPS_DENOMINATOR)
      )
        return null;

      // Calculate the De-/Allocations
      const totalAllocatedAssets = vaultData.marketsV1Data.markets.reduce(
        (sum, market) => sum + market.vaultAssets,
        0n,
      );
      const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;
      if (totalAllocatableAssets <= 0n) return null;
      // const idleBips = BigInt(targetWeightsBips[IDLE] ?? 0);
      // const marketBudget =
      //   (totalAllocatableAssets * (BIPS_DENOMINATOR - idleBips)) / BIPS_DENOMINATOR;
      // const idleTarget = totalAllocatableAssets - marketBudget;

      const targetAmountsAssets: Map<string, bigint> = this.computeTargetAmountsAssets(
        planMarketIds,
        totalAllocatableAssets,
        targetWeightsBips,
      );

      const allocations: ReallocationAction[] = [];
      const deallocations: ReallocationAction[] = [];

      // gather allocations and deallocations across markets
      for (const market of vaultData.marketsV1Data.markets.filter((market) => market.id !== IDLE)) {
        const marketId = market.id.toLowerCase();
        const currentAssets = market.vaultAssets;
        const targetAssets = targetAmountsAssets.get(marketId) ?? 0n;

        // deallocate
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

        // allocate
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

      if (allocations.length === 0 && deallocations.length === 0) return null;
      return { allocations, deallocations };
    } catch (error) {
      console.error("pythonAgent.plan_error", {
        vaultAddress: vaultData.vaultAddress,
        error: error instanceof Error ? error.message : String(error),
      });
      return null;
    }
  }

  private async fetchPlan(snapshot: Snapshot): Promise<Plan> {
    const controller = new AbortController();
    const timeout = setTimeout(() => {
      controller.abort();
    }, POLICY_TIMEOUT_MS);

    try {
      const response = await fetch(`${policyUrl}/plan`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(snapshot),
        signal: controller.signal,
      });

      if (!response.ok) {
        throw new Error(`Policy service returned HTTP ${response.status}`);
      }

      const json = await response.json();
      return PlanSchema.parse(json);
    } finally {
      clearTimeout(timeout);
    }
  }

  private computeTargetAmountsAssets(
    markets: string[],
    totalAllocatableAssets: bigint,
    targetWeightsBips: Plan["targetWeightsBips"],
  ) {
    const targetAmountsAssets = new Map<string, bigint>();
    let assignedAssets = 0n;

    for (const marketId of markets) {
      const weightBips = BigInt(targetWeightsBips[marketId] ?? 0);
      const targetAssets = (totalAllocatableAssets * weightBips) / BIPS_DENOMINATOR;
      targetAmountsAssets.set(marketId, targetAssets);
      assignedAssets += targetAssets;
    }

    // for some cases, a small remainder might occur. For these cases, distribute as evenly as possible
    //  among markets.
    const remainder = totalAllocatableAssets - assignedAssets;
    if (remainder > 0n) {
      const recipientMarketIds = markets
        .map((m) => m.toLowerCase())
        .filter((marketId) => (targetWeightsBips[marketId] ?? 0) > 0);

      const fallbackRecipientMarketIds =
        recipientMarketIds.length > 0 ? recipientMarketIds : markets.map((m) => m.toLowerCase());

      const n = BigInt(fallbackRecipientMarketIds.length);
      if (n > 0n) {
        const q = remainder / n; // base increment to everyone
        const r = remainder % n; // first r recipients get +1

        for (let i = 0; i < fallbackRecipientMarketIds.length; i++) {
          const marketId = fallbackRecipientMarketIds[i];
          if (marketId === undefined) continue;

          const current = targetAmountsAssets.get(marketId) ?? 0n;
          const extra = q + (BigInt(i) < r ? 1n : 0n);
          targetAmountsAssets.set(marketId, current + extra);
        }
      }
    }

    return targetAmountsAssets;
  }

  // meetsMinDeltaBips determines if a reallocation is big enough to justify a rebalance
  private meetsMinDeltaBips(deltaAssets: bigint, totalAllocatableAssets: bigint): boolean {
    if (deltaAssets <= 0n || totalAllocatableAssets <= 0n) return false;
    if (MIN_DELTA_BIPS <= 0n) return true;

    const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
    return deltaBips >= MIN_DELTA_BIPS;
  }
}

export { PythonAgentStrategy as PythonAgent };
