import { readFile } from "node:fs/promises";
import path from "node:path";

import { RuleBasedStrategy } from "../marketV1/ruleBased/index.js";
import { StaticStrategy } from "../marketV1/static/index.js";

import { parseCanonicalFixture } from "./mapCanonicalFixtureToVaultData.js";
import { mapCanonicalFixtureToVaultData } from "./mapCanonicalFixtureToVaultData.js";
import { reallocationToCanonicalOutput } from "./reallocationToTargetWeights.js";

export type CanonicalRunnerStrategyName = "static" | "ruleBased";
export type CanonicalStaticVariant = "equal" | "tvlWeighted";
export type CanonicalRuleBasedVariant = "apyChasing" | "apyTvl";

export async function runCanonicalStrategyFromFile(
  fixturePath: string,
  strategyName: CanonicalRunnerStrategyName,
  variant?: CanonicalStaticVariant | CanonicalRuleBasedVariant,
) {
  const fixtureRaw = await readFile(fixturePath, "utf8");
  return runCanonicalStrategyFromFixture(JSON.parse(fixtureRaw), strategyName, variant);
}

export function runCanonicalStrategyFromFixture(
  fixtureInput: unknown,
  strategyName: CanonicalRunnerStrategyName,
  variant?: CanonicalStaticVariant | CanonicalRuleBasedVariant,
) {
  const fixture = parseCanonicalFixture(fixtureInput);
  const vaultData = mapCanonicalFixtureToVaultData(fixture);
  const strategy = createStrategy(strategyName, variant);
  const reallocation = strategy.findReallocation(vaultData);
  return reallocationToCanonicalOutput(strategyName, vaultData, reallocation);
}

function createStrategy(
  strategyName: CanonicalRunnerStrategyName,
  variant?: CanonicalStaticVariant | CanonicalRuleBasedVariant,
) {
  switch (strategyName) {
    case "static":
      return new StaticStrategy((variant as CanonicalStaticVariant | undefined) ?? "equal");
    case "ruleBased":
      return new RuleBasedStrategy((variant as CanonicalRuleBasedVariant | undefined) ?? "apyTvl");
    default:
      throw new Error(`Unsupported canonical strategy: ${strategyName satisfies never}`);
  }
}

async function main() {
  const strategyArg = process.argv[2];
  const fixtureArg = process.argv[3];
  const variantArg = process.argv[4] as
    | CanonicalStaticVariant
    | CanonicalRuleBasedVariant
    | undefined;

  if (strategyArg !== "static" && strategyArg !== "ruleBased") {
    throw new Error(
      "Usage: tsx runCanonicalStrategy.ts <static|ruleBased> <fixturePath> [variant]",
    );
  }

  const fixturePath = fixtureArg
    ? path.resolve(process.cwd(), fixtureArg)
    : path.resolve(process.cwd(), "fixtures/strategy_input/base_case.json");

  const output = await runCanonicalStrategyFromFile(fixturePath, strategyArg, variantArg);
  process.stdout.write(`${JSON.stringify(output, null, 2)}\n`);
}

if (import.meta.url === `file://${process.argv[1]}`) {
  void main().catch((error: unknown) => {
    console.error(error);
    process.exit(1);
  });
}
