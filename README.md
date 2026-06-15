# Vault v2 Reallocation Bot

Research implementation for allocating a Morpho Vault V2 portfolio across three Base markets. The repository contains a transaction-executing TypeScript allocator, a Python TD3-BC inference service, and the offline data, training, evaluation, and reporting pipeline used by the project.

## Architecture

- `apps/client/`: fetches live vault state, requests or computes target allocations, estimates gas, and submits the vault `multicall` transaction.
- `apps/config/`: selects chains and strategies and loads runtime configuration.
- `python/app/`: FastAPI inference service used by the `pythonAgent` strategy.
- `python/training/`: canonical market-driven transition generation, TD3-BC training, evaluation, and plotting code.
- `apps/client/src/data/`: manual historical-data ingestion. It is intentionally separate from `apps/client/src/bot.ts`.

The configured learned model is intentionally fixed to these Base market IDs:

- `0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137` (yoUSD/USDC)
- `0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda` (WETH/USDC)
- `0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836` (cbBTC/USDC)

Training and evaluation use a fixed `1,000,000` USDC initial portfolio, represented as `1000000000000` raw units for a 6-decimal asset.

## Requirements

- Node.js 22
- pnpm 9.13.2
- Python 3.12
- Foundry for the maintained TypeScript strategy tests

Install dependencies from the repository root:

```bash
corepack enable
pnpm install
python3.12 -m venv python/.venv
python/.venv/bin/pip install -r python/requirements.txt
```

## Live Runtime

The current Base configuration selects `pythonAgent`. Configure `.env` at the repository root:

```env
RPC_URL_8453=https://...
REALLOCATOR_PRIVATE_KEY_8453=0x...
VAULT_WHITELIST_8453=0x...
EXECUTION_INTERVAL_8453=10
PY_POLICY_URL=http://127.0.0.1:8000
```

Start the inference service:

```bash
python/.venv/bin/python -m uvicorn python.app.main:app --host 127.0.0.1 --port 8000
```

Start the allocator in another shell:

```bash
pnpm reallocate
```

The bot runs immediately, repeats at `EXECUTION_INTERVAL_8453` minutes, estimates gas, and submits transactions. There is no dry-run mode.

The Python service loads `python/data/processed/td3bc_policy.pt` by default. Set `POLICY_CHECKPOINT_PATH` to load another compatible checkpoint. The checkpoint must contain the configured three-market order, gas-aware state schema, action schema, training normalization statistics, and the fixed initial-portfolio metadata.

### Live and simulator semantics

The live Python agent validates the checkpoint market set and that returned non-negative integer weights, including `0xidle`, sum to `10_000` bips. The TypeScript `pythonAgent` converts those weights directly into allocation and deallocation actions.

The live Python path intentionally does not enforce simulator withdrawal-liquidity clipping, vault-cap clamping, or the simulator's 10-bps materiality rule. Its minimum-delta filter is disabled. These differences are deliberate; simulated results must not be described as execution-equivalent or as evidence of production safety. On-chain execution can still revert because of protocol state, permissions, liquidity, caps, gas, or stale inputs.

## Offline Pipeline

Run canonical commands from the repository root:

```bash
python/.venv/bin/python -m python.training.generate_transitions_from_market_data
python/.venv/bin/python -m python.training.train_td3bc_from_market_data
python/.venv/bin/python -m python.training.evaluation
```

The transition generator uses the APY-oriented `yield_chasing` behavior policy by default. It moves to the highest-supply-APY market only when the APY improvement reaches 25 bps. Transitions are sorted chronologically and split 70%/15%/15% into train, validation, and held-out test sets. Normalization statistics are fitted on the training split and stored in the checkpoint.

The simulator applies one uniform 10-bps candidate-turnover materiality rule to every evaluated policy. Below-threshold target changes are execution no-ops with no gas or turnover. Simulator deallocations are also clipped to observed available liquidity, `max(totalSupplyAssets - totalBorrowAssets, 0)`. Neither rule is applied by the live Python agent.

Report workflows:

```bash
python/.venv/bin/python -m python.training.train_td3bc_multi_seed --seeds 1,2,3,4,5
python/.venv/bin/python -m python.training.plot_evaluation_results
python/.venv/bin/python -m python.training.rolling_window_evaluation
```

See `python/README.md` for artifact layouts and reproduction details.

## Historical Data

Historical fetching is manual only and is never called by the live bot. Morpho market series are fetched from GraphQL `marketByUniqueKey(...).historicalState` and written under `python/data/raw/`.

Set a fixed ISO-8601 window and vault address, then fetch gas before the market dataset:

```bash
export DATASET_WINDOW_START=2026-01-01T00:00:00Z
export DATASET_WINDOW_END=2026-04-01T00:00:00Z
export VAULT_WHITELIST_8453=0x...

pnpm historical:fetch -- --fetch-gas
pnpm historical:fetch
```

Canonical raw outputs:

- `python/data/raw/base_gas_history.json`
- `python/data/raw/morpho_market_history.json`
- `python/data/raw/morpho_market_dataset.json`
- `python/data/raw/morpho_snapshots.json`

## Canonical Files And Artifacts

- Live allocator: `apps/client/src/bot.ts`, `apps/client/src/index.ts`, `apps/client/src/strategies/marketV1/pythonAgent/index.ts`
- Inference: `python/app/model_inference.py`, `python/app/policy.py`, `python/training/policies.py`, `python/training/policy_runtime.py`
- Training: `python/training/generate_transitions_from_market_data.py`, `python/training/train_td3bc_from_market_data.py`
- Evaluation: `python/training/evaluation.py`, `python/training/rolling_window_evaluation.py`
- Canonical checkpoint: `python/data/processed/td3bc_policy.pt`
- Canonical transitions: `python/data/processed/morpho_market_transitions.json`
- Evaluation summaries and trajectories: `python/data/processed/evaluation_summary.*`, `python/data/processed/trajectories/`
- Report plots: `python/data/processed/plots/`, `python/data/processed/rolling_windows/`
- Multi-seed evidence: `python/data/processed/td3bc_multi_seed/`

## Verification

```bash
pnpm lint
pnpm --filter @vault-v2-reallocation-bot/client typecheck
pnpm test:strategies
python/.venv/bin/python -m unittest discover -s python/training -p 'test_*.py'
python/.venv/bin/python -m unittest discover -s python/app -p 'test_*.py'
```

## Disclaimer

This is research software that submits real transactions. It does not establish production safety, and simulated execution is not equivalent to live protocol execution.
