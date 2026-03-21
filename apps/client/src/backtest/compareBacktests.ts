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
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836",
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda",
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137",
].map((x) => x.toLowerCase());

type StrategyConfig = {
  name: string;
  strategy: any;
};

async function main() {
  const client = createPublicClient({
    chain: base,
    transport: http(),
  });

  const vaultData = await fetchVaultData(VAULT_ADDRESS, client as any);

  const selectedMarkets = vaultData.marketsV1Data.markets.filter((m) =>
    MARKET_IDS.includes(m.id.toLowerCase()),
  );

  const strategies: StrategyConfig[] = [
    { name: "Static Equal", strategy: new StaticStrategy("equal") },
    { name: "Static TVL", strategy: new StaticStrategy("tvlWeighted") },
    { name: "Rule Balanced", strategy: new RuleBasedStrategy("balanced") },
    { name: "Rule APY", strategy: new RuleBasedStrategy("apyChasing") },
    { name: "Rule APY+TVL", strategy: new RuleBasedStrategy("apyTvl") },
  ];

  const results: any[] = [];

  for (const { name, strategy } of strategies) {
    console.log(`\nRunning: ${name}`);

    const backtester = new HistoricalBacktester(strategy, {
      datasetPath: path.resolve(__dirname, "../data/raw/morpho_market_dataset.json"),
      initialAssets: 100_000n * 1_000_000n,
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

    const res = await backtester.run();

    results.push({
      name,
      finalAssets: Number(res.finalAssets) / 1e6,
      totalReturnPct: res.totalReturnPct,
      annualizedReturnPct: res.annualizedReturnPct,
      totalGas: Number(res.totalGasAssets) / 1e6,
      grossYield: Number(res.totalGrossYieldAssets) / 1e6,
      rebalances: res.totalRebalances,
    });
  }

  console.log("\n================ COMPARISON ================\n");

  console.table(
    results.map((r) => ({
      Strategy: r.name,
      "Final ($)": r.finalAssets.toFixed(2),
      "Return %": r.totalReturnPct.toFixed(3),
      "APY %": r.annualizedReturnPct.toFixed(3),
      "Gas ($)": r.totalGas.toFixed(2),
      "Gross Yield ($)": r.grossYield.toFixed(2),
      "Rebalances": r.rebalances,
    })),
  );
}

main().catch((err) => {
  console.error("Comparison failed:", err);
  process.exit(1);
});