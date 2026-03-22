// src/rl/trainMultipleSeeds.ts

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import type { AllocationPolicy, MarketMeta, RlAction, RlState } from "./env";
import { LendingVaultEnv } from "./env";
import { writeDatasetSplits } from "./datasetSplit";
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
  kind: "simple-linear-policy-search";
  seed: number;
  featureNames: string[];
  weights: number[];
  bias: number;
  metrics: {
    trainReward: number;
    valReward: number;
    testReward: number;
    trainFinalAssets: number;
    valFinalAssets: number;
    testFinalAssets: number;
    trainGas: number;
    valGas: number;
    testGas: number;
    trainRebalances: number;
    valRebalances: number;
    testRebalances: number;
  };
  splitPaths: {
    train: string;
    val: string;
    test: string;
  };
};

type EvalResult = {
  finalAssets: bigint;
  totalReward: number;
  totalGasAssets: bigint;
  totalGrossYieldAssets: bigint;
  totalRebalances: number;
};

class SeededRng {
  private state: number;

  constructor(seed = 123456789) {
    this.state = seed >>> 0;
  }

  next(): number {
    this.state = (1664525 * this.state + 1013904223) >>> 0;
    return this.state / 0xffffffff;
  }

  gaussian(mean = 0, std = 1): number {
    let u = 0;
    let v = 0;
    while (u === 0) u = this.next();
    while (v === 0) v = this.next();
    const z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
    return mean + std * z;
  }
}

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

function zeros(n: number): number[] {
  return Array.from({ length: n }, () => 0);
}

function mean(xs: number[]): number {
  return xs.reduce((a, b) => a + b, 0) / xs.length;
}

function std(xs: number[]): number {
  if (xs.length <= 1) return 0;
  const m = mean(xs);
  const variance = xs.reduce((acc, x) => acc + (x - m) ** 2, 0) / xs.length;
  return Math.sqrt(variance);
}

class SimpleLinearPolicy implements AllocationPolicy {
  constructor(
    public weights: number[],
    public bias: number,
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

  mutate(rng: SeededRng, scale = 0.1): SimpleLinearPolicy {
    return new SimpleLinearPolicy(
      this.weights.map((w) => w + rng.gaussian(0, scale)),
      this.bias + rng.gaussian(0, scale),
    );
  }
}

function evaluatePolicy(datasetPath: string, policy: AllocationPolicy): EvalResult {
  const env = createEnv(datasetPath);
  return env.runPolicy(policy);
}

function compositeScore(valReward: number, trainReward: number): number {
  const gapPenalty = Math.max(0, trainReward - valReward) * 0.05;
  return valReward - gapPenalty;
}

function makeSummaryRow(name: string, result: EvalResult) {
  return {
    Strategy: name,
    "Final ($)": (Number(result.finalAssets) / 1e6).toFixed(2),
    Reward: result.totalReward.toFixed(4),
    "Gas ($)": (Number(result.totalGasAssets) / 1e6).toFixed(2),
    "Gross Yield ($)": (Number(result.totalGrossYieldAssets) / 1e6).toFixed(2),
    Rebalances: result.totalRebalances,
  };
}

async function trainOneSeed(
  seed: number,
  splitPaths: { train: string; val: string; test: string },
): Promise<SavedPolicy> {
  const rng = new SeededRng(seed);
  const featureDim = 6;
  let incumbent = new SimpleLinearPolicy(zeros(featureDim), 0);

  let bestTrain = evaluatePolicy(splitPaths.train, incumbent);
  let bestVal = evaluatePolicy(splitPaths.val, incumbent);
  let bestScore = compositeScore(bestVal.totalReward, bestTrain.totalReward);

  const ITERATIONS = 200;
  const CANDIDATES_PER_ITER = 12;
  const MUTATION_SCALE = 0.15;

  for (let iter = 1; iter <= ITERATIONS; iter++) {
    let iterBestPolicy = incumbent;
    let iterBestTrain = bestTrain;
    let iterBestVal = bestVal;
    let iterBestScore = bestScore;

    for (let k = 0; k < CANDIDATES_PER_ITER; k++) {
      const candidate = incumbent.mutate(rng, MUTATION_SCALE);
      const trainResult = evaluatePolicy(splitPaths.train, candidate);
      const valResult = evaluatePolicy(splitPaths.val, candidate);
      const score = compositeScore(valResult.totalReward, trainResult.totalReward);

      if (score > iterBestScore) {
        iterBestScore = score;
        iterBestPolicy = candidate;
        iterBestTrain = trainResult;
        iterBestVal = valResult;
      }
    }

    if (iterBestScore > bestScore) {
      bestScore = iterBestScore;
      incumbent = iterBestPolicy;
      bestTrain = iterBestTrain;
      bestVal = iterBestVal;
    }
  }

  const testResult = evaluatePolicy(splitPaths.test, incumbent);

  return {
    kind: "simple-linear-policy-search",
    seed,
    featureNames: [
      "supplyApy",
      "borrowApy",
      "utilization",
      "logTotalSupply",
      "logTotalBorrow",
      "currentWeight",
    ],
    weights: incumbent.weights,
    bias: incumbent.bias,
    metrics: {
      trainReward: bestTrain.totalReward,
      valReward: bestVal.totalReward,
      testReward: testResult.totalReward,
      trainFinalAssets: Number(bestTrain.finalAssets) / 1e6,
      valFinalAssets: Number(bestVal.finalAssets) / 1e6,
      testFinalAssets: Number(testResult.finalAssets) / 1e6,
      trainGas: Number(bestTrain.totalGasAssets) / 1e6,
      valGas: Number(bestVal.totalGasAssets) / 1e6,
      testGas: Number(testResult.totalGasAssets) / 1e6,
      trainRebalances: bestTrain.totalRebalances,
      valRebalances: bestVal.totalRebalances,
      testRebalances: testResult.totalRebalances,
    },
    splitPaths,
  };
}

async function main() {
  const rawDatasetPath = path.resolve(__dirname, "../data/raw/morpho_market_dataset.json");
  const splitDir = path.resolve(__dirname, "../data/splits");
  const outDir = path.resolve(__dirname, "./seedRuns");
  fs.mkdirSync(outDir, { recursive: true });

  const splitPaths = writeDatasetSplits(rawDatasetPath, splitDir, {
    trainRatio: 0.6,
    valRatio: 0.2,
  });

  const seeds = [1, 2, 3, 4, 5];
  const savedPolicies: SavedPolicy[] = [];

  console.log("Training learned policies across seeds...\n");

  for (const seed of seeds) {
    console.log(`Seed ${seed}...`);
    const saved = await trainOneSeed(seed, splitPaths);
    savedPolicies.push(saved);

    const outPath = path.resolve(outDir, `bestSimplePolicy.seed${seed}.json`);
    fs.writeFileSync(outPath, JSON.stringify(saved, null, 2), "utf8");

    console.log({
      seed,
      trainReward: saved.metrics.trainReward.toFixed(4),
      valReward: saved.metrics.valReward.toFixed(4),
      testReward: saved.metrics.testReward.toFixed(4),
      testFinalAssets: saved.metrics.testFinalAssets.toFixed(2),
      testGas: saved.metrics.testGas.toFixed(2),
      testRebalances: saved.metrics.testRebalances,
    });
    console.log("");
  }

  const learnedRows = savedPolicies.map((p) => ({
    Seed: p.seed,
    "Train Reward": p.metrics.trainReward.toFixed(4),
    "Val Reward": p.metrics.valReward.toFixed(4),
    "Test Reward": p.metrics.testReward.toFixed(4),
    "Test Final ($)": p.metrics.testFinalAssets.toFixed(2),
    "Test Gas ($)": p.metrics.testGas.toFixed(2),
    "Test Rebalances": p.metrics.testRebalances,
  }));

  console.log("\nPer-seed learned policy results:");
  console.table(learnedRows);

  const testFinals = savedPolicies.map((p) => p.metrics.testFinalAssets);
  const testRewards = savedPolicies.map((p) => p.metrics.testReward);
  const testGas = savedPolicies.map((p) => p.metrics.testGas);
  const testRebalances = savedPolicies.map((p) => p.metrics.testRebalances);

  console.log("\nLearned policy summary across seeds:");
  console.table([
    {
      Metric: "Test Final ($)",
      Mean: mean(testFinals).toFixed(4),
      Std: std(testFinals).toFixed(4),
    },
    {
      Metric: "Test Reward",
      Mean: mean(testRewards).toFixed(4),
      Std: std(testRewards).toFixed(4),
    },
    {
      Metric: "Test Gas ($)",
      Mean: mean(testGas).toFixed(4),
      Std: std(testGas).toFixed(4),
    },
    {
      Metric: "Test Rebalances",
      Mean: mean(testRebalances).toFixed(4),
      Std: std(testRebalances).toFixed(4),
    },
  ]);

  const baselinePolicies: Array<{ name: string; policy: AllocationPolicy }> = [
    { name: "Static Equal", policy: new StaticPolicyAdapter("equal") },
    { name: "Rule Balanced", policy: new RulePolicyAdapter("balanced") },
    { name: "Rule APY", policy: new RulePolicyAdapter("apyChasing") },
    { name: "Random", policy: new RandomPolicy({ seed: 42, stickToCurrentProbability: 0.7 }) },
  ];

  const baselineRows = baselinePolicies.map(({ name, policy }) =>
    makeSummaryRow(name, evaluatePolicy(splitPaths.test, policy)),
  );

  const learnedMeanRow = {
    Strategy: "Learned Policy (mean over 5 seeds)",
    "Final ($)": mean(testFinals).toFixed(2),
    Reward: mean(testRewards).toFixed(4),
    "Gas ($)": mean(testGas).toFixed(2),
    "Gross Yield ($)": "-",
    Rebalances: Number(mean(testRebalances).toFixed(2)),
  };

  console.log("\nTest-set comparison vs baselines:");
  console.table([...baselineRows, learnedMeanRow]);

  const aggregatePath = path.resolve(outDir, "multiSeedSummary.json");
  fs.writeFileSync(
    aggregatePath,
    JSON.stringify(
      {
        seeds,
        splitPaths,
        learnedPolicies: savedPolicies,
        learnedSummary: {
          testFinalMean: mean(testFinals),
          testFinalStd: std(testFinals),
          testRewardMean: mean(testRewards),
          testRewardStd: std(testRewards),
          testGasMean: mean(testGas),
          testGasStd: std(testGas),
          testRebalancesMean: mean(testRebalances),
          testRebalancesStd: std(testRebalances),
        },
      },
      null,
      2,
    ),
    "utf8",
  );

  console.log("\nSaved multi-seed summary to:");
  console.log(aggregatePath);
}

main().catch((err) => {
  console.error("trainMultipleSeeds failed:", err);
  process.exit(1);
});