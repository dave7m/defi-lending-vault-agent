// src/rl/evaluateLearnedPolicy.ts

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import type { AllocationPolicy, MarketMeta, RlAction, RlState } from "./env";
import { LendingVaultEnv } from "./env";
import { RulePolicyAdapter, StaticPolicyAdapter } from "./policies";
import { RandomPolicy } from "./randomPolicy";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const INITIAL_ASSETS = 100_000n * 1_000_000n;

const MARKET_IDS = [
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
].map((x) => x.toLowerCase());

const ALLOCATABLE_BIPS = 9_000;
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
  splitPaths: {
    train: string;
    val: string;
    test: string;
  };
};

function buildMarkets(): MarketMeta[] {
  return MARKET_IDS.map((id) => ({
    id,
    loanToken: "0x0000000000000000000000000000000000000000",
    collateralToken: "0x0000000000000000000000000000000000000000",
    oracle: "0x0000000000000000000000000000000000000000",
    irm: "0x0000000000000000000000000000000000000000",
    lltv: 0n,
    capAbsolute: 1n,
  }));
}

function createEnv(datasetPath: string): LendingVaultEnv {
  return new LendingVaultEnv({
    datasetPath,
    initialAssets: INITIAL_ASSETS,
    marketIds: MARKET_IDS,
    markets: buildMarkets(),
    idleStartBips: 1_000n,
    turnoverPenaltyCoeff: 0.01,
    gasPenaltyCoeff: 1.0,
  });
}

function softmax(xs: number[]): number[] {
  const maxX = Math.max(...xs);
  const exps = xs.map((x) => Math.exp(x - maxX));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
}

function extractFeatures(state: RlState): number[][] {
  return state.markets.map((m) => [
    m.supplyApyBips / 10_000,
    m.borrowApyBips / 10_000,
    m.utilizationBips / 10_000,
    Math.log10(Math.max(1, m.totalSupplyAssets)),
    Math.log10(Math.max(1, m.totalBorrowAssets)),
    m.currentWeightBips / 10_000,
  ]);
}

class LoadedLinearPolicy implements AllocationPolicy {
  constructor(
    private readonly weights: number[],
    private readonly bias: number,
  ) {}

  decide(state: RlState): RlAction {
    const feats = extractFeatures(state);
    const marketIds = state.markets.map((m) => m.marketId);

    const scores = feats.map((f) =>
      f.reduce((acc, x, i) => acc + x * (this.weights[i] ?? 0), this.bias),
    );

    const probs = softmax(scores);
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

    return { targetWeightBips: capped };
  }
}

type EvalResult = {
  Strategy: string;
  "Final ($)": string;
  "Return %": string;
  "APY %": string;
  "Gas ($)": string;
  "Gross Yield ($)": string;
  Rebalances: number;
  Reward: string;
};

function summarizeRun(
  name: string,
  env: LendingVaultEnv,
  result: {
    finalAssets: bigint;
    totalReward: number;
    totalGasAssets: bigint;
    totalGrossYieldAssets: bigint;
    totalRebalances: number;
  },
): EvalResult {
  const dataset = (env as unknown as { dataset: { rows: { timestamp: number }[] } }).dataset;
  const startTimestamp = dataset.rows[0]!.timestamp;
  const endTimestamp = dataset.rows[dataset.rows.length - 1]!.timestamp;
  const hours = Math.max(1, Math.floor((endTimestamp - startTimestamp) / 3600));

  const finalAssets = Number(result.finalAssets) / 1e6;
  const initialAssets = Number(INITIAL_ASSETS) / 1e6;
  const totalReturnPct = ((finalAssets / initialAssets) - 1) * 100;
  const annualizedReturnPct =
    (Math.pow(finalAssets / initialAssets, (24 * 365) / hours) - 1) * 100;

  return {
    Strategy: name,
    "Final ($)": finalAssets.toFixed(2),
    "Return %": totalReturnPct.toFixed(3),
    "APY %": annualizedReturnPct.toFixed(3),
    "Gas ($)": (Number(result.totalGasAssets) / 1e6).toFixed(2),
    "Gross Yield ($)": (Number(result.totalGrossYieldAssets) / 1e6).toFixed(2),
    Rebalances: result.totalRebalances,
    Reward: result.totalReward.toFixed(4),
  };
}

async function main() {
  const policyPath = path.resolve(__dirname, "./bestSimplePolicy.json");
  const saved = JSON.parse(fs.readFileSync(policyPath, "utf8")) as SavedPolicy;

  const learnedPolicy = new LoadedLinearPolicy(saved.weights, saved.bias);
  const testPath = saved.splitPaths.test;

  const policies: Array<{ name: string; policy: AllocationPolicy }> = [
    { name: "Static Equal", policy: new StaticPolicyAdapter("equal") },
    { name: "Rule Balanced", policy: new RulePolicyAdapter("balanced") },
    { name: "Rule APY", policy: new RulePolicyAdapter("apyChasing") },
    { name: "Random", policy: new RandomPolicy({ seed: 42, stickToCurrentProbability: 0.7 }) },
    { name: "Learned Policy", policy: learnedPolicy },
  ];

  const results: EvalResult[] = [];

  for (const { name, policy } of policies) {
    const env = createEnv(testPath);
    const run = env.runPolicy(policy);
    results.push(summarizeRun(name, env, run));
  }

  console.table(results);
}

main().catch((err) => {
  console.error("evaluateLearnedPolicy failed:", err);
  process.exit(1);
});