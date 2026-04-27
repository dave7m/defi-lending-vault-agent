/* eslint-disable @typescript-eslint/no-unsafe-argument */
import http, { type IncomingMessage, type ServerResponse } from "node:http";

import { afterEach, describe, expect, it, vi } from "vitest";

import type { VaultV2Data } from "../../../src/utils/types.js";

const MARKET_A_ID = "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa" as const;
const MARKET_B_ID = "0xbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb" as const;

function createTestVaultData(): VaultV2Data {
  return {
    vaultAddress: "0x1111111111111111111111111111111111111111",
    totalAssets: 1_000_000n,
    idleAssets: 0n,
    marketsV1Data: {
      adapterAddress: "0x2222222222222222222222222222222222222222",
      markets: [
        {
          chainId: 1,
          id: MARKET_A_ID,
          params: {
            loanToken: "0x3333333333333333333333333333333333333333",
            collateralToken: "0x4444444444444444444444444444444444444444",
            irm: "0x5555555555555555555555555555555555555555",
            oracle: "0x6666666666666666666666666666666666666666",
            lltv: 0n,
          },
          state: {
            totalSupplyAssets: 600_000n,
            totalSupplyShares: 0n,
            totalBorrowAssets: 300_000n,
            totalBorrowShares: 0n,
            lastUpdate: 0n,
            fee: 0n,
          },
          caps: { absolute: 1_000_000n, relative: 10n ** 18n },
          vaultAssets: 500_000n,
          rateAtTarget: 0n,
          supplyApyBips: 320,
          borrowApyBips: 410,
          utilizationBips: 5000,
        },
        {
          chainId: 1,
          id: MARKET_B_ID,
          params: {
            loanToken: "0x7777777777777777777777777777777777777777",
            collateralToken: "0x8888888888888888888888888888888888888888",
            irm: "0x9999999999999999999999999999999999999999",
            oracle: "0xaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            lltv: 0n,
          },
          state: {
            totalSupplyAssets: 400_000n,
            totalSupplyShares: 0n,
            totalBorrowAssets: 200_000n,
            totalBorrowShares: 0n,
            lastUpdate: 0n,
            fee: 0n,
          },
          caps: { absolute: 1_000_000n, relative: 10n ** 18n },
          vaultAssets: 500_000n,
          rateAtTarget: 0n,
          supplyApyBips: 280,
          borrowApyBips: 360,
          utilizationBips: 5000,
        },
      ],
    },
  };
}

function startMockPolicyServer(
  handler: (req: IncomingMessage, res: ServerResponse) => void | Promise<void>,
): Promise<{ server: http.Server; baseUrl: string }> {
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      Promise.resolve(handler(req, res)).catch((error: unknown) => {
        res.writeHead(500, { "content-type": "application/json" });
        res.end(JSON.stringify({ error: String(error) }));
      });
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const address = server.address();
      if (!address || typeof address === "string") {
        reject(new Error("Failed to start mock policy server"));
        return;
      }
      resolve({
        server,
        baseUrl: `http://127.0.0.1:${address.port}`,
      });
    });
  });
}

function closeServer(server: http.Server): Promise<void> {
  return new Promise((resolve, reject) => {
    server.close((error) => {
      if (error) reject(error);
      else resolve();
    });
  });
}

async function readRequestBody(req: IncomingMessage): Promise<string> {
  let body = "";
  req.setEncoding("utf8");
  for await (const chunk of req) body += String(chunk);
  return body;
}

function mockPolicyUrlAndGas(baseUrl: string) {
  vi.doMock("@vault-v2-reallocation-bot/config", () => ({ policyUrl: baseUrl }));
  vi.doMock("viem/actions", async () => {
    const actual = await vi.importActual<typeof import("viem/actions")>("viem/actions");
    return { ...actual, getGasPrice: vi.fn().mockResolvedValue(0n) };
  });
}

describe("pythonAgent strategy", () => {
  afterEach(() => {
    vi.clearAllMocks();
    vi.unmock("@vault-v2-reallocation-bot/config");
    vi.unmock("viem/actions");
  });

  it("returns null when target weights match current allocations", async () => {
    let requestBody: Record<string, unknown> | undefined;

    const { server, baseUrl } = await startMockPolicyServer(async (req, res) => {
      if (req.method === "POST" && req.url === "/plan") {
        requestBody = JSON.parse(await readRequestBody(req)) as Record<string, unknown>;
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            targetWeightsBips: {
              [MARKET_A_ID]: 5000,
              [MARKET_B_ID]: 5000,
              "0xidle": 0,
            },
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    try {
      vi.resetModules();

      // Mock config so strategy calls our local test server
      // Mock gas price so no real viem client is needed
      mockPolicyUrlAndGas(baseUrl);

      const { PythonAgentStrategy } = await import(
        "../../../src/strategies/marketV1/pythonAgent/index.js"
      );

      const dummyClient = {} as any;
      const strategy = new PythonAgentStrategy(dummyClient);

      const result = await strategy.findReallocation(createTestVaultData());

      expect(result).toBeNull();

      expect(requestBody?.totalAssets).toBe("1000000");
      expect(requestBody?.perMarketCurrentAssets).toEqual({
        [MARKET_A_ID]: "500000",
        [MARKET_B_ID]: "500000",
      });
      expect(requestBody?.markets).toEqual([
        expect.objectContaining({
          marketId: MARKET_A_ID,
          supplyApyBips: 320,
          borrowApyBips: 410,
        }),
        expect.objectContaining({
          marketId: MARKET_B_ID,
          supplyApyBips: 280,
          borrowApyBips: 360,
        }),
      ]);
    } finally {
      await closeServer(server);
    }
  });

  it("produces bigint allocations and deallocations when target weights shift", async () => {
    const { server, baseUrl } = await startMockPolicyServer((req, res) => {
      if (req.method === "POST" && req.url === "/plan") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(
          JSON.stringify({
            targetWeightsBips: {
              [MARKET_A_ID]: 7000,
              [MARKET_B_ID]: 3000,
              "0xidle": 0,
            },
          }),
        );
        return;
      }
      res.writeHead(404).end();
    });

    try {
      vi.resetModules();
      mockPolicyUrlAndGas(baseUrl);

      const { PythonAgentStrategy } = await import(
        "../../../src/strategies/marketV1/pythonAgent/index.js"
      );

      const dummyClient = {} as any;
      const strategy = new PythonAgentStrategy(dummyClient);
      const result = await strategy.findReallocation(createTestVaultData());

      expect(result).not.toBeNull();
      if (!result) return;

      expect(result.allocations).toHaveLength(1);
      expect(result.deallocations).toHaveLength(1);

      expect(result.allocations[0]?.assets).toBe(200_000n);
      expect(result.deallocations[0]?.assets).toBe(200_000n);

      expect(typeof result.allocations[0]?.assets).toBe("bigint");
      expect(typeof result.deallocations[0]?.assets).toBe("bigint");
    } finally {
      await closeServer(server);
    }
  });

  it("returns null when policy service returns invalid JSON", async () => {
    const { server, baseUrl } = await startMockPolicyServer((req, res) => {
      if (req.method === "POST" && req.url === "/plan") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end("{invalid-json");
        return;
      }
      res.writeHead(404).end();
    });

    try {
      vi.resetModules();
      mockPolicyUrlAndGas(baseUrl);

      const { PythonAgentStrategy } = await import(
        "../../../src/strategies/marketV1/pythonAgent/index.js"
      );

      const dummyClient = {} as any;
      const strategy = new PythonAgentStrategy(dummyClient);
      const result = await strategy.findReallocation(createTestVaultData());

      expect(result).toBeNull();
    } finally {
      await closeServer(server);
    }
  });
});
