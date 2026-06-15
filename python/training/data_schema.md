# Canonical Data Schemas

## Market Universe And Units

All canonical datasets, transitions, checkpoints, and evaluations use the same three Base market IDs declared in `python/training/types.py` and `apps/client/src/data/marketIds.ts`.

Asset accounting uses raw 6-decimal USDC units. The fixed experimental initial portfolio is `1000000000000`, representing `1,000,000` USDC.

## Raw Market History

`python/data/raw/morpho_market_history.json` is produced manually from Morpho GraphQL `marketByUniqueKey(...).historicalState`.

Top-level fields:

- `chainId`
- `window.startTimestamp`, `window.endTimestamp`, `window.interval`
- `markets`, keyed by configured market ID

Each market contains timestamped `supplyApy`, `borrowApy`, `utilization`, `supplyAssets`, and `borrowAssets` series.

## Canonical Market Dataset

`python/data/raw/morpho_market_dataset.json` contains:

- `chainId`
- `window`
- chronological `rows`

Each row contains `timestamp`, a gas observation, and a `markets` object keyed by all three market IDs. Each market value contains:

- `supplyApyBips`
- `borrowApyBips`
- `utilizationBips`
- `totalSupplyAssets`
- `totalBorrowAssets`

The canonical pipeline requires the configured market set; it does not dynamically generalize to another universe.

## Live-Compatible Snapshots

`python/data/raw/morpho_snapshots.json` records reconstructed vault snapshots with:

- `chainId`, `vaultAddress`, `timestamp`, `gasPriceWei`, `assetDecimals`
- `totalAssets`
- `perMarketCurrentAssets`
- `markets[]` with market ID, APY, utilization, supply, borrow, and vault-allocation fields

These snapshots are retained as ingestion evidence and for live-schema comparison. They are not the canonical TD3-BC training input; training uses the market dataset and simulator-generated transitions.

## Transition Dataset

`python/data/processed/morpho_market_transitions.json` contains generation metadata and chronological transition records:

- `source_dataset`, `chain_id`, `window`
- behavior-policy and initial-state metadata
- reward, diagnostic, gas, and state-schema configuration
- state/action feature names
- generation diagnostics
- `transitions[]`

Each transition contains `state`, `action`, `reward`, `next_state`, `done`, timestamps, target weights, and simulator diagnostics. State schema version 2 includes total and idle assets/weights, gas price, and seven features per configured market. The action schema contains the three market weights plus `0xidle`.

Transitions are sorted by timestamp and split 70%/15%/15% into train, validation, and test sets. Only training-state statistics are used for normalization.
