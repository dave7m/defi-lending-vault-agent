import type { StrategyName } from "@vault-v2-reallocation-bot/config";
import type { Chain, Client, Transport } from "viem";

import { PythonAgentStrategy } from "./marketV1/pythonAgent";
import { StaticStrategy } from "./marketV1/static";
import { RuleBasedStrategy } from "./marketV1/ruleBased";
import type { Strategy } from "./strategy";

/**
 * Creates a strategy instance based on the strategy name from config.
 * This factory function avoids circular dependencies by keeping strategy
 * class imports in the client package, while config only exports string identifiers.
 */
export function createStrategy(
  client: Client<Transport, Chain>,
  strategyName: StrategyName,
): Strategy {
  console.log("createStrategy called with:", strategyName);

  switch (strategyName) {
    case "static":
      return new StaticStrategy();
    case "ruleBased":
      return new RuleBasedStrategy();
    case "pythonAgent":
      return new PythonAgentStrategy(client);
    default:
      throw new Error(`Unknown strategy: ${strategyName}`);
  }
}