import { readFile } from "node:fs/promises";
import path from "node:path";

import { RuleBasedStrategy } from "../marketV1/ruleBased/index.js";
import { StaticStrategy } from "../marketV1/static/index.js";

import { parseCanonicalFixture } from "./mapCanonicalFixtureToVaultData.js";
import { mapCanonicalFixtureToVaultData } from "./mapCanonicalFixtureToVaultData.js";
import { reallocationToCanonicalOutput } from "./reallocationToTargetWeights.js";

export type CanonicalRunnerStrategyName = "static" | "ruleBased";

export async function runCanonicalStrategyFromFile(
  fixturePath: string,
  strategyName: CanonicalRunnerStrategyName,
) {
  const fixtureRaw = await readFile(fixturePath, "utf8");
  const fixture = parseCanonicalFixture(JSON.parse(fixtureRaw));
  const vaultData = mapCanonicalFixtureToVaultData(fixture);
  const strategy = createStrategy(strategyName);
  const reallocation = await strategy.findReallocation(vaultData);
  return reallocationToCanonicalOutput(strategyName, vaultData, reallocation);
}

function createStrategy(strategyName: CanonicalRunnerStrategyName) {
  switch (strategyName) {
    case "static":
      return new StaticStrategy("equal");
    case "ruleBased":
      return new RuleBasedStrategy("apyTvl");
    default:
      throw new Error(`Unsupported canonical strategy: ${strategyName satisfies never}`);
  }
}

async function main() {
  const strategyArg = process.argv[2];
  const fixtureArg = process.argv[3];

  if (strategyArg !== "static" && strategyArg !== "ruleBased") {
    throw new Error("Usage: tsx runCanonicalStrategy.ts <static|ruleBased> <fixturePath>");
  }

  const fixturePath = fixtureArg
    ? path.resolve(process.cwd(), fixtureArg)
    : path.resolve(process.cwd(), "fixtures/strategy_input/base_case.json");

  const output = await runCanonicalStrategyFromFile(fixturePath, strategyArg);
  process.stdout.write(`${JSON.stringify(output, null, 2)}\n`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  void main().catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
