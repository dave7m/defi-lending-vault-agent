import { z } from "zod";

export const IDLE_KEY = "0xidle" as const;

const bigintStringSchema = z.string().regex(/^\d+$/, "expected unsigned bigint string");
const addressSchema = z.string().regex(/^0x[a-fA-F0-9]{40}$/, "expected 20-byte hex address");
const marketIdSchema = z.string().regex(/^0x[a-fA-F0-9]{64}$/, "expected 32-byte hex market id");

export const CanonicalMarketParamsSchema = z.object({
  loanToken: addressSchema,
  collateralToken: addressSchema,
  oracle: addressSchema,
  irm: addressSchema,
  lltv: bigintStringSchema,
});

export const CanonicalCapsSchema = z.object({
  absolute: bigintStringSchema,
  relative: bigintStringSchema,
});

export const CanonicalFixtureMarketSchema = z.object({
  marketId: marketIdSchema,
  totalSupplyAssets: bigintStringSchema,
  totalBorrowAssets: bigintStringSchema,
  utilizationBips: z.number().int().min(0).max(10_000),
  supplyApyBips: z.number().int().min(0),
  borrowApyBips: z.number().int().min(0),
  params: CanonicalMarketParamsSchema,
  caps: CanonicalCapsSchema.optional(),
});

export const CanonicalFixtureSchema = z.object({
  chainId: z.number().int().nonnegative(),
  vaultAddress: addressSchema.optional(),
  timestamp: z.number().int().nonnegative().optional(),
  totalAssets: bigintStringSchema,
  perMarketCurrentAssets: z.record(marketIdSchema, bigintStringSchema),
  gasPriceWei: bigintStringSchema.optional(),
  marketDefaults: z
    .object({
      adapterAddress: addressSchema.optional(),
      caps: CanonicalCapsSchema.optional(),
    })
    .optional(),
  markets: z.array(CanonicalFixtureMarketSchema).min(1),
});

export const CanonicalStrategyOutputSchema = z.object({
  strategyName: z.string().min(1),
  targetWeightsBips: z
    .record(z.string(), z.number().int().min(0).max(10_000))
    .superRefine((weights, ctx) => {
      if (!(IDLE_KEY in weights)) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: `targetWeightsBips must include ${IDLE_KEY}`,
        });
      }

      const sum = Object.values(weights).reduce((acc, value) => acc + value, 0);
      if (sum !== 10_000) {
        ctx.addIssue({
          code: z.ZodIssueCode.custom,
          message: "targetWeightsBips must sum to 10000",
        });
      }
    }),
});

export type CanonicalFixture = z.infer<typeof CanonicalFixtureSchema>;
export type CanonicalStrategyOutput = z.infer<typeof CanonicalStrategyOutputSchema>;
