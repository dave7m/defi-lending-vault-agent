import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { createPublicClient, http } from "viem";
import { base } from "viem/chains";

import { HistoricalBacktester } from "./simulator";
import { StaticStrategy } from "../strategies/marketV1/static";
import { RuleBasedStrategy } from "../strategies/marketV1/ruleBased";
import { fetchVaultData } from "../utils/fetchers";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const VAULT_ADDRESS = "0xaaaC7eaa39A1Ca1520306d440A0494e9Ad24D3cC" as const;

const MARKET_IDS = [
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836", // cbBTC / USDC
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda", // WETH / USDC
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137", // yoUSD / USDC
].map((x) => x.toLowerCase());

type StrategyChoice =
  | "static-equal"
  | "static-tvl"
  | "rule-balanced"
  | "rule-apy"
  | "rule-apytvl";

function parseChoice(): StrategyChoice {
  const arg = process.argv[2]?.toLowerCase();

  switch (arg) {
    case "static-equal":
    case "static-tvl":
    case "rule-balanced":
    case "rule-apy":
    case "rule-apytvl":
      return arg;
    default:
      console.log("Usage:");
      console.log("  pnpm --filter client exec tsx src/backtest/runBacktest.ts static-equal");
      console.log("  pnpm --filter client exec tsx src/backtest/runBacktest.ts static-tvl");
      console.log("  pnpm --filter client exec tsx src/backtest/runBacktest.ts rule-balanced");
      console.log("  pnpm --filter client exec tsx src/backtest/runBacktest.ts rule-apy");
      console.log("  pnpm --filter client exec tsx src/backtest/runBacktest.ts rule-apytvl");
      process.exit(1);
  }
}

function buildStrategy(choice: StrategyChoice) {
  switch (choice) {
    case "static-equal":
      return new StaticStrategy("equal");
    case "static-tvl":
      return new StaticStrategy("tvlWeighted");
    case "rule-balanced":
      return new RuleBasedStrategy("balanced");
    case "rule-apy":
      return new RuleBasedStrategy("apyChasing");
    case "rule-apytvl":
      return new RuleBasedStrategy("apyTvl");
  }
}

function csvFileName(choice: StrategyChoice) {
  switch (choice) {
    case "static-equal":
      return "backtest_static_equal.csv";
    case "static-tvl":
      return "backtest_static_tvl.csv";
    case "rule-balanced":
      return "backtest_rule_balanced.csv";
    case "rule-apy":
      return "backtest_rule_apy.csv";
    case "rule-apytvl":
      return "backtest_rule_apytvl.csv";
  }
}

async function main() {
  const choice = parseChoice();

  const client = createPublicClient({
    chain: base,
    transport: http(),
  });

  const vaultData = await fetchVaultData(VAULT_ADDRESS, client as any);

  const selectedMarkets = vaultData.marketsV1Data.markets.filter((m) =>
    MARKET_IDS.includes(m.id.toLowerCase()),
  );

  if (selectedMarkets.length !== MARKET_IDS.length) {
    console.error(
      "Expected markets not found.",
      selectedMarkets.map((m) => m.id),
    );
    process.exit(1);
  }

  const strategy = buildStrategy(choice);

  const backtester = new HistoricalBacktester(strategy, {
    datasetPath: path.resolve(__dirname, "../data/raw/morpho_market_dataset.json"),
    initialAssets: 100_000n * 1_000_000n, // 100k USDC, 6 decimals
    adapterAddress: vaultData.marketsV1Data.adapterAddress,
    vaultAddress: vaultData.vaultAddress,
    markets: selectedMarkets.map((m) => ({
      id: m.id.toLowerCase(),
      loanToken: m.params.loanToken,
      collateralToken: m.params.collateralToken,
      oracle: m.params.oracle,
      irm: m.params.irm,
      lltv: m.params.lltv,
      capAbsolute: m.caps.absolute,
    })),
  });

  const result = await backtester.run();

  console.log(`Backtest summary (${choice})`);
  console.log({
    startTimestamp: result.startTimestamp,
    endTimestamp: result.endTimestamp,
    initialAssets: result.initialAssets.toString(),
    finalAssets: result.finalAssets.toString(),
    totalReturnPct: result.totalReturnPct,
    annualizedReturnPct: result.annualizedReturnPct,
    totalGasAssets: result.totalGasAssets.toString(),
    totalGrossYieldAssets: result.totalGrossYieldAssets.toString(),
    totalRebalances: result.totalRebalances,
    maxDrawdownPct: result.maxDrawdownPct,
  });

  const csvLines = [
    [
      "timestamp",
      "totalAssetsBefore",
      "totalAssetsAfterYield",
      "totalAssetsAfterGas",
      "idleAssets",
      "allocatedAssets",
      "grossYieldAssets",
      "gasCostAssets",
      "rebalanced",
      "allocationCount",
      "deallocationCount",
      "turnoverAssets",
      "idleWeightBips",
      "cbbtcWeightBips",
      "wethWeightBips",
      "yousdWeightBips",
    ].join(","),
    ...result.history.map((row) =>
      [
        row.timestamp,
        row.totalAssetsBefore.toString(),
        row.totalAssetsAfterYield.toString(),
        row.totalAssetsAfterGas.toString(),
        row.idleAssets.toString(),
        row.allocatedAssets.toString(),
        row.grossYieldAssets.toString(),
        row.gasCostAssets.toString(),
        row.rebalanced ? "1" : "0",
        row.allocationCount,
        row.deallocationCount,
        row.turnoverAssets.toString(),
        row.weightsBips["0xidle"] ?? 0,
        row.weightsBips["0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836"] ?? 0,
        row.weightsBips["0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda"] ?? 0,
        row.weightsBips["0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137"] ?? 0,
      ].join(","),
    ),
  ];

  const outPath = path.resolve(__dirname, `../data/backtest/${csvFileName(choice)}`);
  fs.writeFileSync(outPath, csvLines.join("\n"), "utf8");
  console.log("Saved CSV:", outPath);
}

main().catch((err) => {
  console.error("Backtest failed:", err);
  process.exit(1);
});