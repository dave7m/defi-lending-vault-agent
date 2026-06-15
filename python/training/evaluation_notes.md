# Evaluation Methodology

## Objective

The canonical evaluation compares the trained TD3-BC policy with `no_op` and four TypeScript strategies in one shared Python simulator. It measures model behavior under a uniform evaluation environment; it does not claim equivalence with live transaction execution.

## Data And Split

- Three fixed Base markets
- Fixed `1,000,000` USDC initial portfolio (`1000000000000` raw units)
- APY-oriented `yield_chasing` behavior policy for transition generation
- Chronological 70% training, 15% validation, and 15% held-out test split
- Training-only normalization statistics stored in the checkpoint

## Reward And Execution Rules

The hourly reward is earned yield minus the flat simulated transaction cost. Rolling portfolio-yield volatility is reported as a diagnostic and is not part of reward.

Every evaluated policy is subject to the simulator's 10-bps candidate-turnover materiality threshold. Below-threshold target changes do not execute and incur no simulated gas or turnover. Every simulated deallocation is also limited by observed available liquidity, `max(total_supply_assets - total_borrow_assets, 0)`.

These rules belong to evaluation. The live Python agent intentionally applies neither simulator liquidity clipping nor the 10-bps materiality threshold, and it does not enforce vault caps.

## Report-Facing Policies

- `td3_bc`
- `no_op`
- `ts_static_equal`
- `ts_static_tvl`
- `ts_rule_apy`
- `ts_rule_apy_tvl`

TypeScript policies preserve their own ranking, weighting, threshold, and minimum-delta logic when called through the canonical worker. The Python simulator remains authoritative for execution, gas, metrics, trajectories, and summaries during evaluation.

## Canonical Evidence

- `python/data/processed/td3bc_policy.pt`
- `python/data/processed/evaluation_summary.json`
- `python/data/processed/evaluation_summary.csv`
- `python/data/processed/trajectories/`
- `python/data/processed/plots/`
- `python/data/processed/rolling_windows/`
- `python/data/processed/td3bc_multi_seed/`

The rolling-window analysis replays the same trained checkpoint on overlapping held-out 7-day windows. It is a descriptive start-date sensitivity check, not a set of independent statistical samples.
