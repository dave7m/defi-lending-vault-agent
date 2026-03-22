// src/rl/evaluatePolicies.ts

import path from "node:path";
import { fileURLToPath } from "node:url";

import { LendingVaultEnv, type AllocationPolicy, type MarketMeta } from "./env";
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
  const datasetPath = path.resolve(__dirname, "../data/raw/morpho_market_dataset.json");

  const policies: Array<{ name: string; policy: AllocationPolicy }> = [
    { name: "Static Equal", policy: new StaticPolicyAdapter("equal") },
    { name: "Rule Balanced", policy: new RulePolicyAdapter("balanced") },
    { name: "Rule APY", policy: new RulePolicyAdapter("apyChasing") },
    { name: "Random", policy: new RandomPolicy({ seed: 42, stickToCurrentProbability: 0.7 }) },
  ];

  const results: EvalResult[] = [];

  for (const { name, policy } of policies) {
    const env = createEnv(datasetPath);
    const run = env.runPolicy(policy);
    results.push(summarizeRun(name, env, run));
  }

  console.table(results);
}

main().catch((err) => {
  console.error("evaluatePolicies failed:", err);
  process.exit(1);
});