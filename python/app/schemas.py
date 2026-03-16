from pydantic import BaseModel


class MarketSnapshot(BaseModel):
    marketId: str
    supplyApyBips: int
    borrowApyBips: int
    utilizationBips: int
    totalSupplyAssets: str
    totalBorrowAssets: str
    vaultAllocationAssets: str


class Snapshot(BaseModel):
    chainId: int
    vaultAddress: str
    timestamp: int
    gasPriceWei: str
    markets: list[MarketSnapshot]
    assetDecimals: int | None = None
    totalAssets: str
    perMarketCurrentAssets: dict[str, str]


class Plan(BaseModel):
    targetWeightsBips: dict[str, int]