import { readFile } from "node:fs/promises";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { IDLE_KEY, CanonicalStrategyOutputSchema } from "../../../src/strategies/fixtures/canonicalTypes.js";
import {
  runCanonicalStrategyFromFile,
  type CanonicalRunnerStrategyName,
} from "../../../src/strategies/fixtures/runCanonicalStrategy.js";

const FIXTURE_PATH = path.resolve(process.cwd(), "fixtures/strategy_input/base_case.json");

async function loadGoldenOutput(strategyName: CanonicalRunnerStrategyName) {
  const fileName =
    strategyName === "static" ? "static_base_case.json" : "rule_based_base_case.json";
  const raw = await readFile(
    path.resolve(process.cwd(), "fixtures/strategy_output", fileName),
    "utf8",
  );
  return CanonicalStrategyOutputSchema.parse(JSON.parse(raw));
}

function expectWeightsToSumToTenThousand(targetWeightsBips: Record<string, number>) {
  const sum = Object.values(targetWeightsBips).reduce((acc, value) => acc + value, 0);
  expect(sum).toBe(10_000);
  expect(targetWeightsBips).toHaveProperty(IDLE_KEY);
}

describe("canonical fixture strategy outputs", () => {
  it("runs static strategy against the canonical fixture", async () => {
    const actual = await runCanonicalStrategyFromFile(FIXTURE_PATH, "static");
    const expected = await loadGoldenOutput("static");

    expect(actual).toEqual(expected);
    expectWeightsToSumToTenThousand(actual.targetWeightsBips);
  });

  it("runs rule-based strategy against the canonical fixture", async () => {
    const actual = await runCanonicalStrategyFromFile(FIXTURE_PATH, "ruleBased");
    const expected = await loadGoldenOutput("ruleBased");

    expect(actual).toEqual(expected);
    expectWeightsToSumToTenThousand(actual.targetWeightsBips);
  });
});
