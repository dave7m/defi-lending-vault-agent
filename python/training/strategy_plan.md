# Strategy Set

## 1. Static Allocation
Fixed weights that never change unless manually reconfigured.

- yoUSD/USDC: 9000 bips
- 0xidle: 1000 bips

## 2. Rule-Based Allocation
Heuristic policy using current market signals such as utilization and idle reserve.

- Keep a fixed idle reserve of 1000 bips
- Penalize markets with very high utilization
- Allocate the remaining 9000 bips proportionally to a market safety score
- Apply a small bonus to currently held positions to reduce churn

## 3. RL Allocation
Offline RL policy trained on historical data to output target weights across markets + idle.

- Input: current vault and market snapshot
- Output: target allocation weights in bips across valid markets + 0xidle
- Training type: offline RL on historical Morpho data
- Action space: allocation vector summing to 10_000
- Reward: return proxy - idle penalty - turnover penalty - risk penalty
- Candidate algorithm: TD3-BC


## Market Universe
- Focus on active markets only
- Exclude dead / near-zero-liquidity markets from allocation targets
- Prefer yoUSD/USDC over syrupUSDC/USDC
- If syrupUSDC remains in the vault, assign it zero weight or filter it out in strategy logic

## Comparison Table

| Strategy Type | Strategy Name | Implemented Now | Purpose |
|---|---|---:|---|
| Static | Fixed Allocation | Yes | Simple benchmark |
| Rule-based | Utilization Heuristic | Yes | Strong hand-crafted baseline |
| RL | TD3-BC Allocation Policy | Later | Main learned strategy |

## RL Algorithm Choice
Primary RL method: TD3-BC
Other methods mentioned in report: BC, CQL


## Shared Output Contract
All strategies output:
- targetWeightsBips as integer weights
- keys = valid market IDs + 0xidle
- values sum to 10_000

We compare three allocation approaches:
1. static fixed-weight allocation,
2. utilization-aware rule-based allocation,
3. offline RL-based allocation trained on historical Morpho data.