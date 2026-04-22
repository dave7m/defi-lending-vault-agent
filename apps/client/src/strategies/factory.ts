import type { StrategyName } from "@vault-v2-reallocation-bot/config";
import type { Chain, Client, Transport } from "viem";

import { PythonAgentStrategy } from "./marketV1/pythonAgent";
import { RuleBasedStrategy } from "./marketV1/ruleBased";
import { SmokeTestReallocate } from "./marketV1/smokeTest";
import { StaticStrategy } from "./marketV1/static";
import type { Strategy } from "./strategy";

type SupportedStrategyName =
  | StrategyName
  | "ruleBasedApyChasing"
  | "ruleBasedApyTvl";

/**
 * Creates a strategy instance based on the strategy name from config.
 * This factory function avoids circular dependencies by keeping strategy
 * class imports in the client package, while config only exports string identifiers.
 */
export function createStrategy(
  client: Client<Transport, Chain>,
  strategyName: SupportedStrategyName,
): Strategy {
  switch (strategyName) {
    case "smokeTest":
      return new SmokeTestReallocate();
    case "ruleBasedApyChasing":
      return new RuleBasedStrategy("apyChasing");
    case "ruleBasedApyTvl":
      return new RuleBasedStrategy("apyTvl");
    case "staticEqual":
      return new StaticStrategy("equal");
    case "staticTvl":
      return new StaticStrategy("tvlWeighted");
    case "pythonAgent":
      return new PythonAgentStrategy(client);
    default:
      throw new Error(`Unknown strategy: ${strategyName}`);
  }
}
