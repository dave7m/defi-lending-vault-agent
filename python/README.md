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

Run these commands from the repo root:

```bash
python -m python.training.generate_transitions_from_market_data
python -m python.training.train_td3bc_from_market_data
python -m python.training.evaluation
```

By default, `python.training.evaluation` now includes:

- the TD3-BC policy
- Python baseline policies
- TS static and rule-based baseline policies via the canonical runner adapter

Expected evaluation artifacts:

- `python/data/processed/evaluation_summary.json`
- `python/data/processed/evaluation_summary.csv`
- `python/data/processed/test_trajectory.csv`

The shared Python simulator and reporting pipeline remain authoritative. TS-backed baselines still preserve their own cap, idle-reserve, and rebalance-threshold semantics.
TS-backed baseline evaluation now uses a persistent TS worker over stdin/stdout for performance; canonical input/output semantics are unchanged.
Transition datasets and learned-policy checkpoints now carry an explicit gas-aware state schema version. Regenerate cached transitions or checkpoints if they predate the current state layout.
When enabled through the Python training/evaluation entrypoints, the simulator volatility penalty is `lambda_vol * sigma_t`, where `sigma_t` is the rolling standard deviation of `r_t = sum_i(w_i,t * supply_apy_i,t)` over the configured episode-local window. The default window length is `24` steps.

Expected artifacts:

- `python/data/processed/morpho_market_transitions.json`
- `python/data/processed/td3bc_policy.pt`
- `python/data/processed/evaluation_summary.json`
- `python/data/processed/test_trajectory.csv`

The older snapshot-based training path is not the main workflow and should not be used for the RL pipeline above.
