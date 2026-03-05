from fastapi import FastAPI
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

app = FastAPI()

@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


IDLE_KEY = "0xidle"
BIPS_DENOMINATOR = 10_000
@app.post("/plan", response_model=Plan)
def plan(snapshot: Snapshot) -> Plan:
    n_markets = len(snapshot.markets)
    n_buckets = n_markets + 1  # markets + idle

    base_weight = BIPS_DENOMINATOR // n_buckets
    assigned = 0

    target_weights_bips: dict[str, int] = {}

    # TODO: Instead of even distribution, use model.
    # evenly distributed across markets (+ idle)
    for market in snapshot.markets:
        target_weights_bips[market.marketId] = base_weight
        assigned += base_weight
    target_weights_bips[IDLE_KEY] = BIPS_DENOMINATOR - assigned

    return Plan(targetWeightsBips=target_weights_bips)