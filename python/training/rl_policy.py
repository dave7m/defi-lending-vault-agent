from typing import Any

IDLE_KEY = "0xidle"
BIPS_DENOMINATOR = 10_000


def rl_policy(snapshot: dict[str, Any]) -> dict[str, int]:
    """
    Placeholder for the future trained RL model.
    For now, return a safe fallback.
    """
    return {IDLE_KEY: BIPS_DENOMINATOR}