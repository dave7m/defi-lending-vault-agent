from .constants import BIPS_DENOMINATOR, IDLE_KEY
from .schemas import Snapshot


def compute_target_weights(snapshot: Snapshot) -> dict[str, int]:
    n_markets = len(snapshot.markets)
    n_buckets = n_markets + 1  # markets + idle

    if n_buckets <= 0:
        return {IDLE_KEY: BIPS_DENOMINATOR}

    base_weight = BIPS_DENOMINATOR // n_buckets
    assigned = 0

    target_weights_bips: dict[str, int] = {}

    for market in snapshot.markets:
        target_weights_bips[market.marketId.lower()] = base_weight
        assigned += base_weight

    target_weights_bips[IDLE_KEY] = BIPS_DENOMINATOR - assigned
    return target_weights_bips