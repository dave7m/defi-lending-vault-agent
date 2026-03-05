// apps/client/test/setup.ts
import { createViemTest } from "@morpho-org/test/vitest";
import { config as dotenvConfig } from "dotenv";
import { mainnet } from "viem/chains";

dotenvConfig();

export const test = createViemTest(mainnet, {
  forkUrl: process.env.RPC_URL_1 ?? mainnet.rpcUrls.default.http[0],
  forkBlockNumber: 24_097_779,
  timeout: 45_000,
});
