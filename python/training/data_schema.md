# Historical Snapshot Format

Each historical observation should mirror the live Python policy input as closely as possible.

## Top-level fields
- chainId: int
- vaultAddress: str
- timestamp: int
- gasPriceWei: str
- assetDecimals: int | null
- totalAssets: str
- perMarketCurrentAssets: dict[str, str]

## markets[]
Each market entry contains:
- marketId: str
- supplyApyBips: int
- borrowApyBips: int
- utilizationBips: int
- totalSupplyAssets: str
- totalBorrowAssets: str
- vaultAllocationAssets: str

## Notes
- numeric asset fields are stored as decimal strings for compatibility with live snapshots
- supplyApyBips and borrowApyBips may be zero or missing initially if unavailable
- each record should represent one full vault snapshot at one timestamp

## Market Filtering
- dead or near-zero-liquidity markets may be removed during preprocessing
- alternatively, they may remain in raw data but receive zero target weight in strategies
- the same filtering rule should be applied consistently across static, rule-based, and RL evaluation