from __future__ import annotations

"""Fixed TS strategy metadata for external policy execution.

These values are copied from fixtures/strategy_input/base_case.json so Python can
rebuild the same canonical snapshot shape that the TS fixture runner expects.
They are intentionally narrow, deterministic assumptions for cross-language
baseline evaluation, not a generalized live metadata source.
"""

from typing import Any

from .policy_runtime import normalize_market_id
from .types import KNOWN_MARKET_IDS

DEFAULT_CHAIN_ID = 8453
DEFAULT_VAULT_ADDRESS = "0x1111111111111111111111111111111111111111"
DEFAULT_ADAPTER_ADDRESS = "0x2222222222222222222222222222222222222222"
DEFAULT_GAS_PRICE_WEI = "1000000"
DEFAULT_CAPS = {
    "absolute": "1000000",
    "relative": "1000000000000000000",
}

TS_MARKET_METADATA_BY_ID: dict[str, dict[str, Any]] = {
    "0x1a3e69d0109bb1be42b80e11034bb6ee98fc466721f26845dc83b2aa8d979137": {
        "params": {
            "loanToken": "0x1000000000000000000000000000000000000001",
            "collateralToken": "0x2000000000000000000000000000000000000001",
            "oracle": "0x3000000000000000000000000000000000000001",
            "irm": "0x4000000000000000000000000000000000000001",
            "lltv": "860000000000000000",
        },
        "caps": {
            "absolute": "600000",
            "relative": "600000000000000000",
        },
    },
    "0x8793cf302b8ffd655ab97bd1c695dbd967807e8367a65cb2f4edaf1380ba1bda": {
        "params": {
            "loanToken": "0x1000000000000000000000000000000000000002",
            "collateralToken": "0x2000000000000000000000000000000000000002",
            "oracle": "0x3000000000000000000000000000000000000002",
            "irm": "0x4000000000000000000000000000000000000002",
            "lltv": "860000000000000000",
        },
        "caps": {
            "absolute": "500000",
            "relative": "500000000000000000",
        },
    },
    "0x9103c3b4e834476c9a62ea009ba2c884ee42e94e6e314a26f04d312434191836": {
        "params": {
            "loanToken": "0x1000000000000000000000000000000000000003",
            "collateralToken": "0x2000000000000000000000000000000000000003",
            "oracle": "0x3000000000000000000000000000000000000003",
            "irm": "0x4000000000000000000000000000000000000003",
            "lltv": "860000000000000000",
        },
        "caps": {
            "absolute": "700000",
            "relative": "700000000000000000",
        },
    },
}


def get_ts_market_metadata(
    market_ids: tuple[str, ...] | list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    ordered_market_ids = [normalize_market_id(market_id) for market_id in (market_ids or KNOWN_MARKET_IDS)]
    metadata: dict[str, dict[str, Any]] = {}
    for market_id in ordered_market_ids:
        if market_id not in TS_MARKET_METADATA_BY_ID:
            raise KeyError(f"missing TS market metadata for {market_id}")
        metadata[market_id] = TS_MARKET_METADATA_BY_ID[market_id]
    return metadata
