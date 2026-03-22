// src/rl/randomPolicy.ts

import type { AllocationPolicy, RlAction, RlState } from "./env";

const TOTAL_BIPS = 10_000;
const IDLE_WEIGHT_BIPS = 1_000;
const ALLOCATABLE_BIPS = TOTAL_BIPS - IDLE_WEIGHT_BIPS;

const MAX_WEIGHT_BIPS_BY_MARKET: Record<string, number> = {
  "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": 7_000,
  "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": 9_000,
  "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": 9_000,
};

type RandomPolicyOptions = {
  rebalanceThresholdBips?: number;
  stickToCurrentProbability?: number;
  seed?: number;
};

class SeededRng {
  private state: number;

  constructor(seed = 123456789) {
    this.state = seed >>> 0;
  }

  next(): number {
    this.state = (1664525 * this.state + 1013904223) >>> 0;
    return this.state / 0xffffffff;
  }
}

function currentMarketWeights(state: RlState): Record<string, number> {
  const out: Record<string, number> = {};
  for (const m of state.markets) {
    out[m.marketId] = m.currentWeightBips;
  }
  return out;
}

function maxAbsShift(
  a: Record<string, number>,
  b: Record<string, number>,
): number {
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  let max = 0;
  for (const k of keys) {
    const d = Math.abs((a[k] ?? 0) - (b[k] ?? 0));
    if (d > max) max = d;
  }
  return max;
}

function sampleRandomWeightsWithCaps(
  marketIds: string[],
  rng: SeededRng,
): Record<string, number> {
  const raw = marketIds.map(() => rng.next());
  const rawSum = raw.reduce((a, b) => a + b, 0);

  const provisional = raw.map((x) =>
    Math.floor((x / rawSum) * ALLOCATABLE_BIPS),
  );

  let used = provisional.reduce((a, b) => a + b, 0);
  provisional[provisional.length - 1]! += ALLOCATABLE_BIPS - used;

  const weights: Record<string, number> = {};
  let remainingBudget = ALLOCATABLE_BIPS;

  for (let i = 0; i < marketIds.length; i++) {
    const id = marketIds[i]!; // safe because we loop over length
    const cap = MAX_WEIGHT_BIPS_BY_MARKET[id] ?? ALLOCATABLE_BIPS;
    const proposed = provisional[i] ?? 0;
    const assigned = Math.min(proposed, cap);

    weights[id] = assigned;
    remainingBudget -= assigned;
  }

  if (remainingBudget > 0) {
    const eligible = marketIds.filter((id) => {
      const current = weights[id] ?? 0;
      const cap = MAX_WEIGHT_BIPS_BY_MARKET[id] ?? ALLOCATABLE_BIPS;
      return current < cap;
    });

    let idx = 0;

    while (remainingBudget > 0 && eligible.length > 0) {
      const id = eligible[idx % eligible.length]!;

      const current = weights[id] ?? 0;
      const cap = MAX_WEIGHT_BIPS_BY_MARKET[id] ?? ALLOCATABLE_BIPS;

      if (current < cap) {
        weights[id] = current + 1;
        remainingBudget -= 1;
      }

      idx += 1;
      if (idx > 100_000) break;
    }
  }

  return weights;
}

export class RandomPolicy implements AllocationPolicy {
  private readonly rng: SeededRng;
  private readonly rebalanceThresholdBips: number;
  private readonly stickToCurrentProbability: number;

  constructor(opts: RandomPolicyOptions = {}) {
    this.rng = new SeededRng(opts.seed ?? 42);
    this.rebalanceThresholdBips = opts.rebalanceThresholdBips ?? 200;
    this.stickToCurrentProbability =
      opts.stickToCurrentProbability ?? 0.7;
  }

  decide(state: RlState): RlAction {
    const current = currentMarketWeights(state);

    // sometimes do nothing (very important baseline behavior)
    if (this.rng.next() < this.stickToCurrentProbability) {
      return { targetWeightBips: current };
    }

    const marketIds = state.markets.map((m) => m.marketId);

    const sampled = sampleRandomWeightsWithCaps(marketIds, this.rng);

    // prevent tiny useless changes
    if (maxAbsShift(current, sampled) < this.rebalanceThresholdBips) {
      return { targetWeightBips: current };
    }

    return { targetWeightBips: sampled };
  }
}