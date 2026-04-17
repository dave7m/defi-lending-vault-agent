from __future__ import annotations

import os
from pathlib import Path

from training.policies import TD3BCPolicyAdapter, load_td3bc_policy

DEFAULT_CHECKPOINT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "td3bc_policy.pt"

_MODEL: TD3BCPolicyAdapter | None = None
_MODEL_PATH: Path | None = None


def get_checkpoint_path() -> Path:
    configured = os.environ.get("POLICY_CHECKPOINT_PATH", "").strip()
    return Path(configured) if configured else DEFAULT_CHECKPOINT_PATH


def get_policy_model() -> TD3BCPolicyAdapter:
    global _MODEL, _MODEL_PATH

    checkpoint_path = get_checkpoint_path().resolve()
    if _MODEL is None or _MODEL_PATH != checkpoint_path:
        try:
            _MODEL = load_td3bc_policy(checkpoint_path)
        except ValueError as exc:
            raise RuntimeError(f"invalid learned-policy checkpoint: {exc}") from exc
        _MODEL_PATH = checkpoint_path
    return _MODEL


def reset_policy_model() -> None:
    global _MODEL, _MODEL_PATH
    _MODEL = None
    _MODEL_PATH = None
