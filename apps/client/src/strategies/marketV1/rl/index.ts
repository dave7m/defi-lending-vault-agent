import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import type { Chain, Client, Transport } from "viem";

import { ReallocationAction, VaultV2Data } from "../../../utils/types";
import { Strategy } from "../../strategy";
import { encodeMarketParamsV1 } from "../utils";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const IDLE = "0xidle";
const BIPS_DENOMINATOR = 10_000n;
const ALLOCATABLE_BIPS = 9_000;
const MIN_DELTA_BIPS = 0n;

const MAX_WEIGHT_BIPS_BY_MARKET: Record<string, number> = {
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": 7_000,
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": 9_000,
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": 9_000,
};

type SavedPolicy = {
  kind: string;
  featureNames: string[];
  weights: number[];
  bias: number;
};

type LiveMarketFeatures = {
  marketId: string;
  supplyApyBips: number;
  borrowApyBips: number;
  utilizationBips: number;
  totalSupplyAssets: number;
  totalBorrowAssets: number;
  currentWeightBips: number;
};

export class RLStrategy implements Strategy {
  private readonly weights: number[];
  private readonly bias: number;

  constructor(_client: Client<Transport, Chain>) {
    const policyPath = path.resolve(__dirname, "../../../../src/rl/bestSimplePolicy.json");
    const saved = JSON.parse(fs.readFileSync(policyPath, "utf8")) as SavedPolicy;

    this.weights = saved.weights;
    this.bias = saved.bias;
  }

  async findReallocation(vaultData: VaultV2Data) {
    try {
      const targetWeightsBips = this.computeLivePlan(vaultData);

      if (Object.keys(targetWeightsBips).length === 0) return null;

      const totalWeight = Object.values(targetWeightsBips).reduce((sum, current) => sum + current, 0);
      if (totalWeight !== Number(BIPS_DENOMINATOR)) {
        console.error("RL.invalid_plan_sum", {
          vaultAddress: vaultData.vaultAddress,
          totalWeight,
          targetWeightsBips,
        });
        return null;
      }

      const totalAllocatedAssets = vaultData.marketsV1Data.markets.reduce(
        (sum, market) => sum + market.vaultAssets,
        0n,
      );
      const totalAllocatableAssets = vaultData.idleAssets + totalAllocatedAssets;
      if (totalAllocatableAssets <= 0n) return null;

      const marketIds = vaultData.marketsV1Data.markets.map((m) => m.id.toLowerCase());

      const targetAmountsAssets = this.computeTargetAmountsAssets(
        marketIds,
        totalAllocatableAssets,
        targetWeightsBips,
      );

      const allocations: ReallocationAction[] = [];
      const deallocations: ReallocationAction[] = [];

      for (const market of vaultData.marketsV1Data.markets) {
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

      console.log("RL.targetWeightsBips", targetWeightsBips);

      if (allocations.length === 0 && deallocations.length === 0) return null;
      return { allocations, deallocations };
    } catch (error) {
      console.error("RL.plan_error", {
        vaultAddress: vaultData.vaultAddress,
        error: error instanceof Error ? error.message : String(error),
      });
      return null;
    }
  }

  private computeLivePlan(vaultData: VaultV2Data): Record<string, number> {
    const markets = this.extractLiveFeatures(vaultData);
    const marketIds = markets.map((m) => m.marketId);

    const scores = markets.map((m) => {
      const features = [
        m.supplyApyBips / 10_000,
        m.borrowApyBips / 10_000,
        m.utilizationBips / 10_000,
        Math.log10(Math.max(1, m.totalSupplyAssets)),
        Math.log10(Math.max(1, m.totalBorrowAssets)),
        m.currentWeightBips / 10_000,
      ];

      return features.reduce((acc, x, i) => acc + x * (this.weights[i] ?? 0), this.bias);
    });

    const probs = this.softmax(scores);
    const rawWeights = probs.map((p) => Math.floor(p * ALLOCATABLE_BIPS));
    const used = rawWeights.reduce((a, b) => a + b, 0);

    if (rawWeights.length > 0) {
      rawWeights[rawWeights.length - 1] =
        (rawWeights[rawWeights.length - 1] ?? 0) + (ALLOCATABLE_BIPS - used);
    }

    const capped: Record<string, number> = {};
    let remaining = ALLOCATABLE_BIPS;

    for (let i = 0; i < marketIds.length; i++) {
      const id = marketIds[i];
      if (!id) continue;

      const cap = MAX_WEIGHT_BIPS_BY_MARKET[id] ?? ALLOCATABLE_BIPS;
      const w = Math.min(rawWeights[i] ?? 0, cap);
      capped[id] = w;
      remaining -= w;
    }

    if (remaining > 0) {
      const eligible = marketIds.filter((id) => {
        if (!id) return false;
        const current = capped[id] ?? 0;
        const cap = MAX_WEIGHT_BIPS_BY_MARKET[id] ?? ALLOCATABLE_BIPS;
        return current < cap;
      });

      let idx = 0;
      while (remaining > 0 && eligible.length > 0) {
        const id = eligible[idx % eligible.length];
        if (!id) break;

        const current = capped[id] ?? 0;
        const cap = MAX_WEIGHT_BIPS_BY_MARKET[id] ?? ALLOCATABLE_BIPS;

        if (current < cap) {
          capped[id] = current + 1;
          remaining -= 1;
        }

        idx += 1;
        if (idx > 100_000) break;
      }
    }

    capped[IDLE] = Number(BIPS_DENOMINATOR) - ALLOCATABLE_BIPS;
    return capped;
  }

  private extractLiveFeatures(vaultData: VaultV2Data): LiveMarketFeatures[] {
    const totalAssets = vaultData.totalAssets > 0n ? vaultData.totalAssets : 1n;

    return vaultData.marketsV1Data.markets.map((market) => {
      const state = market.state as unknown as Record<string, unknown>;

      const totalSupplyAssets = Number(market.state.totalSupplyAssets);
      const totalBorrowAssets = Number(market.state.totalBorrowAssets);

      const supplyApyBips = this.getNumberField(state["supplyApyBips"]);
      const borrowApyBips = this.getNumberField(state["borrowApyBips"]);
      const utilizationBips =
        this.getNumberField(state["utilizationBips"]) ||
        (market.state.totalSupplyAssets > 0n
          ? Number((market.state.totalBorrowAssets * 10_000n) / market.state.totalSupplyAssets)
          : 0);

      const currentWeightBips = Number((market.vaultAssets * BIPS_DENOMINATOR) / totalAssets);

      return {
        marketId: market.id.toLowerCase(),
        supplyApyBips,
        borrowApyBips,
        utilizationBips,
        totalSupplyAssets,
        totalBorrowAssets,
        currentWeightBips,
      };
    });
  }

  private softmax(xs: number[]): number[] {
    const maxX = Math.max(...xs);
    const exps = xs.map((x) => Math.exp(x - maxX));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((x) => x / sum);
  }

  private computeTargetAmountsAssets(
    markets: string[],
    totalAllocatableAssets: bigint,
    targetWeightsBips: Record<string, number>,
  ) {
    const targetAmountsAssets = new Map<string, bigint>();
    let assignedAssets = 0n;

    for (const marketId of markets) {
      const weightBips = BigInt(targetWeightsBips[marketId] ?? 0);
      const targetAssets = (totalAllocatableAssets * weightBips) / BIPS_DENOMINATOR;
      targetAmountsAssets.set(marketId, targetAssets);
      assignedAssets += targetAssets;
    }

    const remainder = totalAllocatableAssets - assignedAssets;
    if (remainder > 0n) {
      const recipientMarketIds = markets
        .map((m) => m.toLowerCase())
        .filter((marketId) => (targetWeightsBips[marketId] ?? 0) > 0);

      const fallbackRecipientMarketIds =
        recipientMarketIds.length > 0 ? recipientMarketIds : markets.map((m) => m.toLowerCase());

      const n = BigInt(fallbackRecipientMarketIds.length);
      if (n > 0n) {
        const q = remainder / n;
        const r = remainder % n;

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

  private meetsMinDeltaBips(deltaAssets: bigint, totalAllocatableAssets: bigint): boolean {
    if (deltaAssets <= 0n || totalAllocatableAssets <= 0n) return false;
    if (MIN_DELTA_BIPS <= 0n) return true;

    const deltaBips = (deltaAssets * BIPS_DENOMINATOR) / totalAllocatableAssets;
    return deltaBips >= MIN_DELTA_BIPS;
  }

  private getNumberField(value: unknown): number {
    if (typeof value === "number") return Number.isFinite(value) ? value : 0;
    if (typeof value === "bigint") return Number(value);
    if (typeof value === "string") {
      const parsed = Number(value);
      return Number.isFinite(parsed) ? parsed : 0;
    }
    return 0;
  }
}

export { RLStrategy as rl};