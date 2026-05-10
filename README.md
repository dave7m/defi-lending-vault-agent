# Vault v2 Reallocation Bot (Master Project)

Goal: run a reproducible reallocation “bot” for **Morpho Vaults v2** that periodically computes a target allocation across a vault’s markets and submits the corresponding on-chain reallocation transaction.

This repository is the execution layer for our master project strategies:
- **TypeScript strategies** (in-repo, deterministic / rule-based stubs)
- **Agent-driven policy** via an **optional Python policy service** (for learned or externally computed allocations)


---

## What this repo contains

- `apps/client/`  
  The runtime bot:
  - fetches vault + market state (RPC + Morpho endpoints)
  - loads the active strategy
  - computes a reallocation plan
  - submits the transaction with a configured EOA

- `apps/config/`  
  Chain + strategy selection and any per-strategy configuration.

- `python/`  
  A small FastAPI service that returns allocation decisions for the `pythonAgent` strategy.

---

## Prerequisites (Linux + Windows)

Install on the host:
- Git
- Node.js **>= 20** (includes Corepack)
- Python **>= 3.10** for the policy service
- pnpm

Enable pnpm via Corepack (Linux/macOS shell):
```bash
corepack enable
````

Enable pnpm via Corepack (Windows PowerShell):

```powershell
corepack enable
```

---

## 1) Clone the repository

```bash
git clone https://github.com/dave7m/defi-lending-vault-agent.git
cd vault-v2-reallocation-bot
```

---

## 2) Install dependencies

From the repo root:

```bash
pnpm install
```

Notes:

* This is a pnpm workspace (monorepo). `pnpm install` at the root installs everything.

---

## 3) Configure environment variables

Create a `.env` file in the repo root.

### Required per chain

For each chain you run, set:

* `RPC_URL_<chainId>`: HTTPS RPC endpoint
* `REALLOCATOR_PRIVATE_KEY_<chainId>`: EOA private key (hex, `0x...`)
* `VAULT_WHITELIST_<chainId>`: comma-separated vault addresses
* `EXECUTION_INTERVAL_<chainId>`: minutes between runs

Example for **Base mainnet** (chain id `8453`):

```env
RPC_URL_8453=https://base-mainnet.g.alchemy.com/v2/<API_KEY>
REALLOCATOR_PRIVATE_KEY_8453=0xabc123...deadbeef
VAULT_WHITELIST_8453=0xbeeF010f9cb27031ad51e3333f9aF9C6B1228183
EXECUTION_INTERVAL_8453=10
```

Security constraints:

* Use a dedicated hot wallet with limited funds.
* The EOA must have the vault’s required on-chain permissions (allocator/manager role, depending on vault config).
* Never commit `.env`.

---

## 4) Select chain(s) and strategy

Edit:

* `apps/config/src/config.ts`

You define which chains run and which strategy each chain uses.

The exact strategy names available depend on `apps/config/src/types.ts` and `apps/client/src/strategies/factory.ts`.

---

## 5) Run the bot

From the repo root:

```bash
pnpm reallocate
```

What it does:

* loads chain config from `apps/config`
* reads secrets from `.env`
* loops every `EXECUTION_INTERVAL_<chainId>` minutes
* for each whitelisted vault:

  * builds a snapshot of the vault/markets
  * computes a plan using the selected strategy
  * submits the reallocation transaction (if needed)

---

## 6) Python policy service

Use this only if the configured strategy is `pythonAgent`.

### 6.1 Configure the bot to call the service

Add to `.env`:

```env
PY_POLICY_URL=http://127.0.0.1:8000
```

### 6.2 Start the service (Linux/macOS)

```bash
cd python
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 6.3 Start the service (Windows PowerShell)

```powershell
cd python
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Then run the bot (repo root):

```bash
pnpm reallocate
```

### 6.4 Offline TD3-BC evaluation

Single-seed training/evaluation:

```bash
python -m python.training.train_td3bc_from_market_data
```

Multi-seed report workflow:

```bash
python -m python.training.train_td3bc_multi_seed --seeds 1,2,3,4,5
```

The multi-seed workflow writes per-seed checkpoints/evaluation outputs and aggregate
JSON/CSV summaries under `python/data/processed/td3bc_multi_seed/`. See
`python/README.md` for the artifact layout and options.

The default report-facing comparison set is `td3_bc`, `no_op`,
`ts_static_equal`, `ts_static_tvl`, `ts_rule_apy`, and `ts_rule_apy_tvl`.
`ts_static_equal` is the report-facing equal-weight baseline because it preserves
the live TypeScript strategy semantics; the Python-native `equal_weight` helper
remains available for internal sanity checks and transition setup.
Canonical evaluation writes one trajectory CSV per evaluated policy under
`python/data/processed/trajectories/` for report plotting and deeper analysis.
Generate report figures with:

```bash
python -m python.training.plot_evaluation_results
```

Run the held-out rolling 7-day start-date robustness check with:

```bash
python -m python.training.rolling_window_evaluation
```

This writes CSV summaries and figures under
`python/data/processed/rolling_windows/`. The check uses only the held-out test
period, applies the same trained TD3-BC checkpoint to each overlapping 7-day
window, resets each policy to the same idle initial state, and should be
interpreted descriptively because the windows overlap.

Offline evaluation uses simulator-side rebalance materiality filtering
(`--rebalance-materiality-bips`, default `10`). `number_of_reallocations` now
means materially executed reallocations; exact target/current mismatches remain
available as `target_change_steps` diagnostics. Deallocations are also
liquidity-constrained in the canonical simulator: executable withdrawal is capped
by `max(total_supply_assets - total_borrow_assets, 0)` at each timestep, with
partial-exit diagnostics exported in summaries and trajectories. Canonical
training/evaluation uses raw token base units; the default initial balance is
`1000000000000`, representing `1,000,000` USDC at 6 decimals. For the Base POC,
simulator gas cost is a flat `10000` raw USDC units (`0.01` USDC) per materially
executed rebalance and zero for execution no-ops.

---

## Repo layout (relevant parts)

* `apps/client/src/bot.ts`
  Orchestrates the run loop and per-vault execution.

* `apps/client/src/strategies/`
  Strategy interface + implementations.

* `apps/client/src/api/` and `apps/client/graphql/`
  Data fetching layer (SDK/GraphQL queries).

* `apps/config/src/config.ts`
  Which chains run, and which strategy is used.

* `python/app/main.py`
  FastAPI entrypoint for policy-based allocations.

---

## Common commands

Run from repo root:

```bash
pnpm reallocate
pnpm lint
pnpm test
```

(Exact script names are defined in the root `package.json` / workspace packages.)

---

## Troubleshooting

### pnpm not found

Corepack is disabled or Node is too old.

Linux/macOS:

```bash
corepack enable
pnpm -v
```

Windows PowerShell:

```powershell
corepack enable
pnpm -v
```

### Bot cannot submit transactions

* RPC URL is wrong, rate-limited, or blocked.
* Private key is unfunded (no gas).
* EOA lacks the vault role needed to reallocate.
* Vault not in `VAULT_WHITELIST_<chainId>` or chain config not enabled.

### Python agent returns plans that fail on-chain

The client enforces sanity checks (market IDs must exist in the vault, weights must sum to 10_000 bips, caps/risk constraints may be enforced). Keep the Python policy output conservative and aligned with current vault markets.

---

## Disclaimer

This repository submits real transactions if pointed at mainnet RPC endpoints. It is research tooling and can lose funds via gas, misconfiguration, or strategy errors. Use dedicated wallets and small budgets for testing.
