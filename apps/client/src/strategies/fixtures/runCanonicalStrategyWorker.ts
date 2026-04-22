import readline from "node:readline";

import { z } from "zod";

import {
  CanonicalRuleBasedVariant,
  CanonicalStaticVariant,
  runCanonicalStrategyFromFixture,
} from "./runCanonicalStrategy.js";

const workerRequestSchema = z.object({
  strategyName: z.union([z.literal("static"), z.literal("ruleBased")]),
  variant: z.string().min(1).optional(),
  fixturePayload: z.unknown(),
});

type WorkerResponse =
  | {
      ok: true;
      result: {
        strategyName: string;
        targetWeightsBips: Record<string, number>;
      };
    }
  | {
      ok: false;
      error: string;
    };

function writeResponse(response: WorkerResponse) {
  process.stdout.write(`${JSON.stringify(response)}\n`);
}

async function main() {
  const rl = readline.createInterface({
    input: process.stdin,
    crlfDelay: Infinity,
    terminal: false,
  });

  for await (const rawLine of rl) {
    const line = rawLine.trim();
    if (!line) {
      continue;
    }

    try {
      const request = workerRequestSchema.parse(JSON.parse(line));
      const result = runCanonicalStrategyFromFixture(
        request.fixturePayload,
        request.strategyName,
        request.variant as CanonicalStaticVariant | CanonicalRuleBasedVariant | undefined,
      );
      writeResponse({ ok: true, result });
    } catch (error: unknown) {
      const message = error instanceof Error ? error.message : String(error);
      writeResponse({ ok: false, error: message });
    }
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  void main().catch((error: unknown) => {
    const message = error instanceof Error ? (error.stack ?? error.message) : String(error);
    process.stderr.write(`${message}\n`);
    process.exit(1);
  });
}
