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
- TD3-BC training on those transitions
- held-out evaluation on the same simulator core

Run these commands from the repo root:

```bash
python -m python.training.generate_transitions_from_market_data
python -m python.training.train_td3bc_from_market_data
python -m python.training.evaluation
```

Expected artifacts:

- `python/data/processed/morpho_market_transitions.json`
- `python/data/processed/td3bc_policy.pt`
- `python/data/processed/evaluation_summary.json`
- `python/data/processed/test_trajectory.csv`

The older snapshot-based training path is not the main workflow and should not be used for the RL pipeline above.
