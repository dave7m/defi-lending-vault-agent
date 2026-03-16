from fastapi import FastAPI, HTTPException

from .policy import compute_target_weights
from .schemas import Plan, Snapshot
from .validation import validate_target_weights

app = FastAPI()


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.post("/plan", response_model=Plan)
def plan(snapshot: Snapshot) -> Plan:
    try:
        target_weights_bips = compute_target_weights(snapshot)

        valid_market_ids = {market.marketId.lower() for market in snapshot.markets}
        validate_target_weights(target_weights_bips, valid_market_ids)

        return Plan(targetWeightsBips=target_weights_bips)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Internal policy error: {exc}") from exc