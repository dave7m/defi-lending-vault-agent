# Python Policy Service

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r python/requirements.txt
```

## API Service

```bash
source .venv/bin/activate
python -m uvicorn python.app.main:app --host 0.0.0.0 --port 8000 --reload
```

## Market-Driven RL Workflow

The canonical offline pipeline is market-driven and uses:

- `python/data/raw/morpho_market_dataset.json`
- `python.training.simulator.MarketDrivenVaultSimulator`
- simulator-generated transitions
- TD3-BC minibatch training on those transitions
- held-out evaluation on the same simulator core
- gas price as part of the learned policy state vector
- optional volatility penalty in simulator reward, based on the rolling standard deviation of the portfolio instantaneous yield proxy over an episode-local window
- simulator-side rebalance materiality filtering before gas, turnover execution, and reallocation counts are applied
- liquidity-constrained deallocation execution, where available liquidity is `max(total_supply_assets - total_borrow_assets, 0)`
- raw token base units for simulator accounting; the default initial balance is `1000000000000`, representing `1,000,000` USDC at 6 decimals

Run these commands from the repo root:

```bash
python -m python.training.generate_transitions_from_market_data
python -m python.training.train_td3bc_from_market_data
python -m python.training.evaluation
```

For report-ready robustness checks across several deterministic seeds, run:

```bash
python -m python.training.train_td3bc_multi_seed --seeds 1,2,3,4,5
```

The multi-seed command reuses the same market-driven TD3-BC training and held-out
evaluation pipeline as the single-seed command. It trains one checkpoint per seed,
evaluates each checkpoint against the current policy set, then aggregates the
TD3-BC metrics across seeds. When the default shared transition cache under the
multi-seed output directory is stale or was generated with different simulator
reward settings, the command regenerates that managed cache before training.

Default multi-seed outputs are written under:

- `python/data/processed/td3bc_multi_seed/shared/morpho_market_transitions.json`
- `python/data/processed/td3bc_multi_seed/seeds/seed_0001/checkpoints/td3bc_policy.pt`
- `python/data/processed/td3bc_multi_seed/seeds/seed_0001/evaluation/evaluation_summary.json`
- `python/data/processed/td3bc_multi_seed/seeds/seed_0001/evaluation/evaluation_summary.csv`
- `python/data/processed/td3bc_multi_seed/seeds/seed_0001/evaluation/trajectories/trajectory_td3_bc.csv`
- `python/data/processed/td3bc_multi_seed/seeds/seed_0001/evaluation/trajectories/trajectory_<policy_name>.csv`
- `python/data/processed/td3bc_multi_seed/aggregate/multi_seed_summary.json`
- `python/data/processed/td3bc_multi_seed/aggregate/multi_seed_summary.csv`

The aggregate JSON contains per-seed artifact paths, TD3-BC evaluation metrics,
validation losses, training metadata, and mean/std/min/max statistics for final
assets, cumulative return, annualized return, gas, turnover, reallocation count,
drawdown, Sharpe-like ratio, validation loss, and the reallocation diagnostic
counts. The aggregate CSV mirrors the same report-facing fields with one row per
seed plus aggregate rows.

Useful options:

```bash
python -m python.training.train_td3bc_multi_seed \
  --seeds 7,11,19 \
  --epochs 100 \
  --rebalance-materiality-bips 10 \
  --output-dir python/data/processed/td3bc_multi_seed_report
```

For quick local validation without launching TS-backed baseline adapters:

```bash
python -m python.training.train_td3bc_multi_seed \
  --seeds 1 \
  --epochs 1 \
  --exclude-ts-external-policies \
  --output-dir /tmp/td3bc_multi_seed_smoke
```

By default, `python.training.evaluation` now includes:

- `td3_bc`
- `no_op`
- `ts_static_equal`
- `ts_static_tvl`
- `ts_rule_apy`
- `ts_rule_apy_tvl`

The TS-backed baselines run through the canonical TS worker adapter, preserving
the TS strategy ranking/weighting, rebalance-threshold, and min-delta semantics.
`ts_static_equal` is the report-facing equal-weight baseline because it preserves
the live TypeScript strategy semantics. The older Python-native `equal_weight`
and `rule_based` helpers remain available for transition setup, tests, and
internal experiments, but are not part of the default report-facing comparison
set.

Expected evaluation artifacts:

- `python/data/processed/evaluation_summary.json`
- `python/data/processed/evaluation_summary.csv`
- `python/data/processed/trajectories/trajectory_td3_bc.csv`
- `python/data/processed/trajectories/trajectory_no_op.csv`
- `python/data/processed/trajectories/trajectory_ts_static_equal.csv`
- `python/data/processed/trajectories/trajectory_ts_static_tvl.csv`
- `python/data/processed/trajectories/trajectory_ts_rule_apy.csv`
- `python/data/processed/trajectories/trajectory_ts_rule_apy_tvl.csv`

Each trajectory CSV is produced by the same backtest pass as the summary metrics
and uses a consistent schema across policies. The rows include step index,
timestamp, total assets, cumulative reward, drawdown, gas, turnover, material
reallocation diagnostics, idle allocation, per-market assets/weights, per-market
target weights, APY/utilization snapshots, and reward decomposition fields. The
summary JSON metadata includes a `trajectory_paths` map for the evaluated
policies.

Generate report-ready comparison plots from the saved evaluation artifacts:

```bash
python -m python.training.plot_evaluation_results
```

By default this reads `python/data/processed/evaluation_summary.json` and
`python/data/processed/trajectories/`, then writes PNGs under
`python/data/processed/plots/` for the canonical report-facing policy set.
Use `--policies` to explicitly plot internal/debug baselines from older or
custom summaries. Useful options:

```bash
python -m python.training.plot_evaluation_results \
  --evaluation-dir python/data/processed \
  --output-dir python/data/processed/plots

python -m python.training.plot_evaluation_results \
  --evaluation-dir python/data/processed/td3bc_multi_seed/seeds/seed_0001/evaluation \
  --output-dir python/data/processed/td3bc_multi_seed/seeds/seed_0001/evaluation/plots
```

Generated plots include:

- `equity_curves.png`
- `allocation_weights_<policy_name>.png`
- `cumulative_gas_by_strategy.png`
- `cumulative_turnover_by_strategy.png`
- `material_reallocation_counts_by_strategy.png`
- `reward_curves_by_strategy.png`
- `utility_summary.png`

Run a held-out rolling-window robustness check for start-date sensitivity:

```bash
python -m python.training.rolling_window_evaluation
```

The rolling-window check uses only the held-out test period from the existing
chronological split. It evaluates complete 7-day windows stepped forward by
1 day, resets every strategy to the same idle initial allocation with
`1000000000000` raw USDC base units, and reuses the already trained TD3-BC
checkpoint without retraining per window. Because windows overlap, the outputs
are descriptive robustness diagnostics, not independent statistical samples.
By default the policy set is the same report-facing set as canonical evaluation;
Python-native `equal_weight` is only included when explicitly requested with
`--policies`.

Rolling-window outputs are written under `python/data/processed/rolling_windows/`:

- `rolling_window_results.csv`
- `rolling_window_summary.csv`
- `rolling_window_td3bc_vs_ts_rule_apy.csv`
- `rolling_window_metadata.json`
- `rolling_7d_cumulative_return_by_strategy.png`
- `rolling_7d_annualized_return_by_strategy.png`
- `rolling_7d_td3bc_minus_apy_return_difference.png`
- `rolling_7d_return_boxplot_by_strategy.png`
- `rolling_7d_reallocation_count_by_strategy.png`
- `rolling_7d_liquidity_constrained_steps_by_strategy.png`

The shared Python simulator and reporting pipeline remain authoritative. TS-backed
baselines still preserve their own ranking/weighting, rebalance-threshold, and
min-delta semantics, but no longer impose a strategy-level idle reserve or
vault-cap clamp.
TS-backed baseline evaluation now uses a persistent TS worker over stdin/stdout for performance; canonical input/output semantics are unchanged.
Transition datasets and learned-policy checkpoints now carry an explicit gas-aware state schema version. Regenerate cached transitions or checkpoints if they predate the current state layout.
When enabled through the Python training/evaluation entrypoints, the simulator volatility penalty is `lambda_vol * sigma_t`, where `sigma_t` is the rolling standard deviation of `r_t = sum_i(w_i,t * supply_apy_i,t)` over the configured episode-local window. The default window length is `24` steps.

Reallocation metrics use simulator-side execution semantics:

- `rebalance_materiality_bips` defaults to `10`; candidate turnover below this threshold is treated as an execution no-op.
- `number_of_reallocations` is report-facing and now means materially executed reallocations only.
- `material_reallocation_steps` is the explicit equivalent of `number_of_reallocations`.
- `target_change_steps` counts exact target/current weight mismatches before materiality filtering.
- `zero_turnover_rebalance_steps` counts target changes that were below the simulator materiality threshold and therefore did not execute or incur gas.
- deallocations are capped by observed market liquidity at each timestep; if desired exit size exceeds `total_supply_assets - total_borrow_assets`, only the liquid portion executes.
- `number_of_liquidity_constrained_steps` and `total_constrained_deallocation_assets` summarize partial-exit constraints in evaluation outputs.
- trajectory CSVs include desired, executed, constrained, and available-liquidity deallocation fields for liquidity analysis.

Earlier exact-mismatch counting overstated economic rebalancing for Python-native policies such as `equal_weight`; the exact mismatch count is now retained as `target_change_steps` for diagnostics.

Expected artifacts:

- `python/data/processed/morpho_market_transitions.json`
- `python/data/processed/td3bc_policy.pt`
- `python/data/processed/evaluation_summary.json`
- `python/data/processed/evaluation_summary.csv`
- `python/data/processed/trajectories/trajectory_<policy_name>.csv`

The older snapshot-based training path is not the main workflow and should not be used for the RL pipeline above.
