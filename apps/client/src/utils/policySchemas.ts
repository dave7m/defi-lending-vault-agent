import { z } from "zod";

export const IDLE_KEY = "0xidle" as const;

export const MarketSnapshotSchema = z.object({
  marketId: z.string(),
  supplyApyBips: z.number(),
  borrowApyBips: z.number(),
  utilizationBips: z.number(),
  totalSupplyAssets: z.string().regex(/^\d+$/, "totalSupplyAssets must be a bigint string"),
  totalBorrowAssets: z.string().regex(/^\d+$/, "totalBorrowAssets must be a bigint string"),
  vaultAllocationAssets: z.string().regex(/^\d+$/, "vaultAllocationAssets must be a bigint string"),
});

export const SnapshotSchema = z.object({
  chainId: z.number(),
  vaultAddress: z.string().regex(/^0x.+$/, "vaultAddress must be 0x-prefixed"),
  timestamp: z.number(),
  gasPriceWei: z.string(),
  assetDecimals: z.number().int().nonnegative().optional(),
  totalAssets: z.string().regex(/^\d+$/, "totalAssets must be a bigint string"),
  perMarketCurrentAssets: z.record(
    z.string(),
    z.string().regex(/^\d+$/, "perMarketCurrentAssets values must be bigint strings"),
  ),
  markets: z.array(MarketSnapshotSchema),
});

export const PlanSchema = z
  .object({
    targetWeightsBips: z.record(z.string(), z.number().int().min(0).max(10_000)),
  })
  .superRefine((value, ctx) => {
    const weights = Object.values(value.targetWeightsBips);
    if (weights.length === 0) return;

    if (!(IDLE_KEY in value.targetWeightsBips)) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: "targetWeightsBips must include 0xidle",
        path: ["targetWeightsBips"],
      });
    }

    const sum = weights.reduce((acc, weight) => acc + weight, 0);
    if (sum !== 10_000) {
      ctx.addIssue({
        code: z.ZodIssueCode.custom,
        message: "targetWeightsBips must sum to 10000",
        path: ["targetWeightsBips"],
      });
    }
  });

export type MarketSnapshot = z.infer<typeof MarketSnapshotSchema>;
export type Snapshot = z.infer<typeof SnapshotSchema>;
export type Plan = z.infer<typeof PlanSchema>;
