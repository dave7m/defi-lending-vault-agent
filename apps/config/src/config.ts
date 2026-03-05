import { base, Chain } from "viem/chains";

import { StrategyName } from "./types";

export const chains: { chain: Chain; strategy: StrategyName }[] = [
  { chain: base, strategy: "pythonAgent" },
];

export function getPolicyUrl(): string {
  return process.env.PY_POLICY_URL ?? "http://127.0.0.1:8000";
}
