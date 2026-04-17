from __future__ import annotations

from .model_inference import get_policy_model
from .schemas import Snapshot


def compute_target_weights(snapshot: Snapshot) -> dict[str, int]:
    return get_policy_model().predict_target_weights(snapshot)
