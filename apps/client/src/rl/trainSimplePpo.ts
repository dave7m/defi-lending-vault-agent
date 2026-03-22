// src/rl/trainSimplePpo.ts

import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import type { AllocationPolicy, MarketMeta, RlAction, RlState } from "./env";
import { LendingVaultEnv } from "./env";
import { writeDatasetSplits } from "./datasetSplit";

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
  featureNames: string[];
  weights: number[];
  bias: number;
  metrics: {
    trainReward: number;
    valReward: number;
    trainFinalAssets: number;
    valFinalAssets: number;
    trainGas: number;
    valGas: number;
    trainRebalances: number;
    valRebalances: number;
  };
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

function sampleGaussian(mean = 0, std = 1): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  const z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  return mean + std * z;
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

class SimpleLinearPolicy implements AllocationPolicy {
  constructor(
    public weights: number[],
    public bias = 0,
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

  mutate(scale = 0.1): SimpleLinearPolicy {
    return new SimpleLinearPolicy(
      this.weights.map((w) => w + sampleGaussian(0, scale)),
      this.bias + sampleGaussian(0, scale),
    );
  }
}

function evaluatePolicy(datasetPath: string, policy: AllocationPolicy) {
  const env = createEnv(datasetPath);
  return env.runPolicy(policy);
}

function compositeScore(valReward: number, trainReward: number): number {
  const gapPenalty = Math.max(0, trainReward - valReward) * 0.05;
  return valReward - gapPenalty;
}

async function main() {
  const rawDatasetPath = path.resolve(__dirname, "../data/raw/morpho_market_dataset.json");
  const splitDir = path.resolve(__dirname, "../data/splits");
  const splitPaths = writeDatasetSplits(rawDatasetPath, splitDir, {
    trainRatio: 0.6,
    valRatio: 0.2,
  });

  const featureDim = 6;
  let incumbent = new SimpleLinearPolicy(zeros(featureDim), 0);

  const initialTrain = evaluatePolicy(splitPaths.train, incumbent);
  const initialVal = evaluatePolicy(splitPaths.val, incumbent);

  let bestTrain = initialTrain;
  let bestVal = initialVal;
  let bestScore = compositeScore(initialVal.totalReward, initialTrain.totalReward);

  console.log(
    `Initial trainReward=${initialTrain.totalReward.toFixed(4)} valReward=${initialVal.totalReward.toFixed(4)}`,
  );

  const ITERATIONS = 200;
  const CANDIDATES_PER_ITER = 12;
  const MUTATION_SCALE = 0.15;

  for (let iter = 1; iter <= ITERATIONS; iter++) {
    let iterBestPolicy = incumbent;
    let iterBestTrain = bestTrain;
    let iterBestVal = bestVal;
    let iterBestScore = bestScore;

    for (let k = 0; k < CANDIDATES_PER_ITER; k++) {
      const candidate = incumbent.mutate(MUTATION_SCALE);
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

    if (iter % 10 === 0 || iter === 1) {
      console.log(
        `iter=${iter} trainReward=${bestTrain.totalReward.toFixed(4)} valReward=${bestVal.totalReward.toFixed(4)} valFinal=${(
          Number(bestVal.finalAssets) / 1e6
        ).toFixed(2)} valGas=${(Number(bestVal.totalGasAssets) / 1e6).toFixed(2)} valRebalances=${
          bestVal.totalRebalances
        }`,
      );
    }
  }

  const saved: SavedPolicy = {
    kind: "simple-linear-policy-search",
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
      trainFinalAssets: Number(bestTrain.finalAssets) / 1e6,
      valFinalAssets: Number(bestVal.finalAssets) / 1e6,
      trainGas: Number(bestTrain.totalGasAssets) / 1e6,
      valGas: Number(bestVal.totalGasAssets) / 1e6,
      trainRebalances: bestTrain.totalRebalances,
      valRebalances: bestVal.totalRebalances,
    },
    splitPaths,
  };

  const outPath = path.resolve(__dirname, "./bestSimplePolicy.json");
  fs.writeFileSync(outPath, JSON.stringify(saved, null, 2), "utf8");

  console.log("\nSaved best policy to:");
  console.log(outPath);

  console.log("\nBest policy found:");
  console.log({
    weights: incumbent.weights.map((x) => Number(x.toFixed(6))),
    bias: Number(incumbent.bias.toFixed(6)),
  });

  console.log("\nBest train result:");
  console.log({
    finalAssets: (Number(bestTrain.finalAssets) / 1e6).toFixed(2),
    totalReward: bestTrain.totalReward.toFixed(4),
    totalGas: (Number(bestTrain.totalGasAssets) / 1e6).toFixed(2),
    grossYield: (Number(bestTrain.totalGrossYieldAssets) / 1e6).toFixed(2),
    rebalances: bestTrain.totalRebalances,
  });

  console.log("\nBest val result:");
  console.log({
    finalAssets: (Number(bestVal.finalAssets) / 1e6).toFixed(2),
    totalReward: bestVal.totalReward.toFixed(4),
    totalGas: (Number(bestVal.totalGasAssets) / 1e6).toFixed(2),
    grossYield: (Number(bestVal.totalGrossYieldAssets) / 1e6).toFixed(2),
    rebalances: bestVal.totalRebalances,
  });
}

main().catch((err) => {
  console.error("trainSimplePpo failed:", err);
  process.exit(1);
});