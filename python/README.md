# Python Policy Service

## Setup

```bash
cd python
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
cd python
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

## RL Workflow

Historical market data stays under `python/data/raw/` and is consumed offline only.

```bash
python python/training/generate_transitions_from_market_data.py
python python/training/train_td3bc_from_market_data.py
python python/training/evaluation.py
```

The TD3-BC workflow trains from simulator-generated transitions and evaluates TD3-BC plus baselines on a held-out chronological window using the same `MarketDrivenVaultSimulator` core.
