# Initial Backtest Metrics

Current proxy reward:
reward = -0.5 * idle_penalty - 0.3 * turnover_penalty - 0.2 * risk_penalty

Metrics tracked:
- average reward
- total reward
- average idle weight
- average weighted utilization
- average turnover

Purpose:
- compare static vs rule-based before RL
- validate the offline evaluation pipeline
- later extend reward with realized yield / APY terms


## Initial backtest result:
- Static allocation achieved a better proxy reward than the rule-based policy.
- The rule-based policy reduced weighted utilization exposure.
- However, the benefit was offset by higher turnover.
- This indicates that the current reward function strongly penalizes allocation churn.
- Next step: tune reward weights and later incorporate realized return / yield signals.


Phase 6 prepares the offline RL dataset by converting ordered historical snapshots into transition tuples:
(state, action, reward, next_state, done).

Current state features:
- total assets
- gas price
- per-market utilization
- per-market current weight
- total supply
- total borrow
- APY placeholders

Current actions:
- allocation weights per market plus idle

Current reward:
- proxy reward combining idle penalty, turnover penalty, and utilization-risk penalty