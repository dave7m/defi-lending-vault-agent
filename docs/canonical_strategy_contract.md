# Canonical Strategy Contract

## Purpose

The canonical fixture contract keeps TypeScript strategy tests and Python evaluation adapters aligned on one decision-time snapshot and one weight-based output format.

It is used by:

- `fixtures/strategy_input/base_case.json`
- `apps/client/src/strategies/fixtures/`
- `apps/client/test/vitest/strategies/canonicalFixture.test.ts`
- `python/training/canonical_policy_snapshot.py`
- `python/training/external_policies.py`

## Input

The fixture represents one vault decision point. Required information includes:

- chain, vault, timestamp, and total-assets context
- current per-market vault assets
- gas price
- the configured three markets
- supply and borrow APY, utilization, total supply, and total borrow
- Morpho market parameters needed to encode TypeScript actions
- deterministic cap fields required by the `MarketV1Data` fixture type

Idle assets are derived as `totalAssets - sum(perMarketCurrentAssets)`.

Cap fields are fixture/type inputs only in the current canonical strategy runners. The active static, rule-based, and Python-agent strategies do not call `capTargets.ts`, and the canonical contract must not claim that target weights are cap-clamped.

## Output

The canonical decision output is:

```json
{
  "strategyName": "static",
  "targetWeightsBips": {
    "0xmarketA": 3333,
    "0xmarketB": 3333,
    "0xmarketC": 3334,
    "0xidle": 0
  }
}
```

Rules:

- weights are non-negative integers
- `0xidle` is present
- all weights sum to `10_000` bips
- market IDs match the configured market universe

The fixture runner converts TypeScript reallocation actions back into final target weights. The contract is a decision summary, not transaction calldata or execution sequencing.

## Evaluation Bridge

During canonical evaluation, Python starts a persistent TypeScript worker and sends simulator states mapped to this snapshot shape. TypeScript returns strategy target weights; Python then applies the shared simulator's execution, gas, materiality, liquidity, metric, and reporting rules.

The TypeScript policy's ranking and strategy-level threshold behavior are preserved. The simulator then applies its uniform 10-bps evaluation materiality rule to all policies.

## Live Runtime Difference

The live `pythonAgent` service also returns `targetWeightsBips`, but the live TypeScript strategy converts them directly into transaction actions with its minimum-delta filter disabled. It does not apply simulator withdrawal-liquidity clipping, simulator materiality filtering, or vault-cap clamping.

The live allocator estimates gas and submits the vault transaction. Therefore this shared weight contract does not establish simulated/live execution equivalence.
