# Python Inference, Training, And Evaluation

The Python code has two distinct paths:

- `python/app/` serves live TD3-BC inference to the TypeScript allocator.
- `python/training/` generates offline transitions, trains TD3-BC, evaluates policies in the simulator, and produces report artifacts.

Historical ingestion remains a manual TypeScript command and is not part of the live bot loop.

## Environment

Python 3.12 is the supported environment for the checked-in workflow.

```bash
python3.12 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
```

The requirements cover FastAPI/Uvicorn, Pydantic, NumPy, Matplotlib, and PyTorch. No obsolete BC-only dependency is required.

## Live Inference Service

From the repository root:

```bash
python/.venv/bin/python -m uvicorn python.app.main:app --host 127.0.0.1 --port 8000
```

`POST /plan` accepts the live policy snapshot and returns `targetWeightsBips`. The service loads `python/data/processed/td3bc_policy.pt` unless `POLICY_CHECKPOINT_PATH` is set.

Checkpoint loading validates:

- state and action dimensions
- gas-aware state schema version and feature names
- exactly the configured three market IDs in the configured order
- training-state normalization statistics
- the `1,000,000` USDC initial portfolio metadata (`1000000000000` raw units)

Inference normalizes live state with the training statistics, runs the TD3-BC actor, converts its four outputs to three market weights plus `0xidle`, and validates a non-negative integer sum of `10_000` bips.

The live service intentionally does not apply vault caps, simulator withdrawal-liquidity clipping, or the simulator's 10-bps materiality filter. Those are not inference rules. The TypeScript `pythonAgent` has its own minimum-delta filter disabled and sends the resulting allocation/deallocation plan to the transaction-executing bot.

## Fixed Experimental Scope

The model is intentionally specialized to:

- `0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137` (yoUSD/USDC)
- `0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda` (WETH/USDC)
- `0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836` (cbBTC/USDC)

The canonical initial portfolio is fixed at `1,000,000` USDC. The simulator uses raw 6-decimal units, so the configured value is `1000000000000`.

## Canonical Offline Pipeline

Run commands from the repository root.

### 1. Generate transitions

```bash
python/.venv/bin/python -m python.training.generate_transitions_from_market_data
```

Inputs:

- `python/data/raw/morpho_market_dataset.json`
- the three configured markets
- the fixed initial portfolio

The default behavior policy is `yield_chasing`: allocate to the highest-supply-APY market, but retain the current primary market unless the alternative improves supply APY by at least 25 bps. The canonical cached artifact records `behavior_policy: yield_chasing` and `initial_setup: equal_weight`.

Output:

- `python/data/processed/morpho_market_transitions.json`

The transition payload includes state/action schemas, reward and gas configuration, generation diagnostics, and `(state, action, reward, next_state, done)` records.

### 2. Train TD3-BC

```bash
python/.venv/bin/python -m python.training.train_td3bc_from_market_data
```

Transitions are ordered by timestamp and split chronologically:

- 70% training
- 15% validation
- 15% held-out test

State normalization statistics are fitted only on the training split and reused for validation, test evaluation, and live inference. Training performs minibatch TD3-BC updates, tracks validation policy loss, and writes the checkpoint metadata needed by inference and evaluation.

Output:

- `python/data/processed/td3bc_policy.pt`

This is the canonical single-seed checkpoint. Legacy BC and superseded trainer workflows are not part of the current implementation.

### 3. Evaluate

```bash
python/.venv/bin/python -m python.training.evaluation
```

The default report-facing policies are:

- `td3_bc`
- `no_op`
- `ts_static_equal`
- `ts_static_tvl`
- `ts_rule_apy`
- `ts_rule_apy_tvl`

TypeScript baselines are called through the persistent canonical worker, while Python owns the shared simulator and output schema.

The simulator applies the same 10-bps candidate-turnover materiality rule to every evaluated policy. A below-threshold target change is an execution no-op and incurs no simulated gas or turnover. The simulator also caps deallocations at observed market liquidity, `max(total_supply_assets - total_borrow_assets, 0)`, and records partial-exit diagnostics. These evaluation semantics intentionally differ from live Python-agent execution.

The reward is earned hourly yield minus the flat simulated transaction cost. The default flat cost is `10000` raw USDC units (`0.01` USDC) for each materially executed rebalance. Rolling volatility is diagnostic only and does not affect reward.

Outputs:

- `python/data/processed/evaluation_summary.json`
- `python/data/processed/evaluation_summary.csv`
- `python/data/processed/trajectories/trajectory_<policy_name>.csv`

## Report Reproduction

Multi-seed training and evaluation:

```bash
python/.venv/bin/python -m python.training.train_td3bc_multi_seed --seeds 1,2,3,4,5
```

Outputs are grouped under `python/data/processed/td3bc_multi_seed/`:

- `shared/morpho_market_transitions.json`
- `seeds/seed_####/checkpoints/td3bc_policy.pt`
- `seeds/seed_####/evaluation/evaluation_summary.{json,csv}`
- `seeds/seed_####/evaluation/trajectories/`
- `aggregate/multi_seed_summary.{json,csv}`

Generate the canonical comparison plots:

```bash
python/.venv/bin/python -m python.training.plot_evaluation_results
```

This reads the canonical evaluation summary and trajectories and writes PNG files under `python/data/processed/plots/`.

Run the held-out rolling 7-day start-date sensitivity analysis:

```bash
python/.venv/bin/python -m python.training.rolling_window_evaluation
```

It uses overlapping windows from the held-out test period, resets each policy to the same fixed initial portfolio, and reuses the canonical checkpoint without retraining. Outputs are written under `python/data/processed/rolling_windows/`. Because windows overlap, these are descriptive robustness results rather than independent samples.

## Manual Historical Ingestion

The TypeScript ingestion code reads Morpho GraphQL `marketByUniqueKey(...).historicalState`. Set a fixed window and fetch gas before building the market dataset:

```bash
export DATASET_WINDOW_START=2026-01-01T00:00:00Z
export DATASET_WINDOW_END=2026-04-01T00:00:00Z
export VAULT_WHITELIST_8453=0x...

pnpm historical:fetch -- --fetch-gas
pnpm historical:fetch
```

Raw outputs remain under `python/data/raw/` and are not generated by `apps/client/src/bot.ts`.

## Maintained Tests

```bash
python/.venv/bin/python -m unittest discover -s python/training -p 'test_*.py'
python/.venv/bin/python -m unittest discover -s python/app -p 'test_*.py'
```

These cover simulator accounting and constraints, chronological transition generation, TD3-BC training/checkpoint compatibility, evaluation/report plumbing, TypeScript policy adapters, and live inference parity.
