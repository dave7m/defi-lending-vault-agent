from .constants import BIPS_DENOMINATOR, IDLE_KEY


def validate_target_weights(
    target_weights_bips: dict[str, int],
    valid_market_ids: set[str],
) -> None:
    if IDLE_KEY not in target_weights_bips:
        raise ValueError(f"Missing required idle key: {IDLE_KEY}")

    if not target_weights_bips:
        raise ValueError("target_weights_bips must not be empty")

    allowed_keys = {market_id.lower() for market_id in valid_market_ids}
    allowed_keys.add(IDLE_KEY)

    for market_id, weight in target_weights_bips.items():
        market_id_lower = market_id.lower()

        if market_id_lower not in allowed_keys:
            raise ValueError(f"Invalid market id in plan: {market_id}")

        if not isinstance(weight, int):
            raise ValueError(f"Weight for {market_id} must be an integer")

        if weight < 0:
            raise ValueError(f"Weight for {market_id} must be nonnegative")

    total_weight = sum(target_weights_bips.values())
    if total_weight != BIPS_DENOMINATOR:
        raise ValueError(
            f"Target weights must sum to {BIPS_DENOMINATOR}, got {total_weight}"
        )