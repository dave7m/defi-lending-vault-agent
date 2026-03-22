// src/rl/runPolicies.ts

import path from "node:path";
import { fileURLToPath } from "node:url";

import { LendingVaultEnv } from "./env";
import { RulePolicyAdapter, StaticPolicyAdapter } from "./policies";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MARKET_IDS = [
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
].map((x) => x.toLowerCase());

async function main() {
  const datasetPath = path.resolve(
    __dirname,
    "../data/raw/morpho_market_dataset.json",
  );

  const markets = [
    {
      id: "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
      loanToken: "0x0000000000000000000000000000000000000000",
      collateralToken: "0x0000000000000000000000000000000000000000",
      oracle: "0x0000000000000000000000000000000000000000",
      irm: "0x0000000000000000000000000000000000000000",
      lltv: 0n,
      capAbsolute: 1n,
    },
    {
      id: "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
      loanToken: "0x0000000000000000000000000000000000000000",
      collateralToken: "0x0000000000000000000000000000000000000000",
      oracle: "0x0000000000000000000000000000000000000000",
      irm: "0x0000000000000000000000000000000000000000",
      lltv: 0n,
      capAbsolute: 1n,
    },
    {
      id: "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
      loanToken: "0x0000000000000000000000000000000000000000",
      collateralToken: "0x0000000000000000000000000000000000000000",
      oracle: "0x0000000000000000000000000000000000000000",
      irm: "0x0000000000000000000000000000000000000000",
      lltv: 0n,
      capAbsolute: 1n,
    },
  ];

  const policies = [
    { name: "Static Equal", policy: new StaticPolicyAdapter("equal") },
    { name: "Static TVL", policy: new StaticPolicyAdapter("tvlWeighted") },
    { name: "Rule Balanced", policy: new RulePolicyAdapter("balanced") },
    { name: "Rule APY", policy: new RulePolicyAdapter("apyChasing") },
    { name: "Rule APY+TVL", policy: new RulePolicyAdapter("apyTvl") },
  ];

  const results: any[] = [];

  for (const { name, policy } of policies) {
    const env = new LendingVaultEnv({
      datasetPath,
      initialAssets: 100_000n * 1_000_000n,
      marketIds: MARKET_IDS,
      markets,
      idleStartBips: 1_000n,
      turnoverPenaltyCoeff: 0.01,
      gasPenaltyCoeff: 1.0,
    });

    const res = env.runPolicy(policy);

    const dataset = (env as any).dataset;
    const startTimestamp = dataset.rows[0].timestamp;
    const endTimestamp = dataset.rows[dataset.rows.length - 1].timestamp;
    const hours = Math.max(1, Math.floor((endTimestamp - startTimestamp) / 3600));

    const finalAssets = Number(res.finalAssets) / 1e6;
    const initialAssets = 100_000;
    const totalReturnPct = ((finalAssets / initialAssets) - 1) * 100;
    const annualizedReturnPct =
      (Math.pow(finalAssets / initialAssets, (24 * 365) / hours) - 1) * 100;

    results.push({
      Strategy: name,
      "Final ($)": finalAssets.toFixed(2),
      "Return %": totalReturnPct.toFixed(3),
      "APY %": annualizedReturnPct.toFixed(3),
      "Gas ($)": (Number(res.totalGasAssets) / 1e6).toFixed(2),
      "Gross Yield ($)": (Number(res.totalGrossYieldAssets) / 1e6).toFixed(2),
      Rebalances: res.totalRebalances,
      Reward: res.totalReward.toFixed(4),
    });
  }

  console.table(results);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});