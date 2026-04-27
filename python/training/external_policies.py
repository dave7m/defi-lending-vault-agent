from __future__ import annotations

"""External TS-backed policy adapters for shared evaluation."""

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .canonical_policy_snapshot import build_canonical_policy_snapshot
from .policy_runtime import normalize_market_id, validate_target_weights
from .ts_policy_worker import TsPolicyWorker
from .types import KNOWN_MARKET_IDS, SimulatorState

DEFAULT_TS_WORKER_TIMEOUT_SECONDS = 10.0

StaticVariant = str
RuleVariant = str

def _target_weights_to_policy_weights(
    target_weights_bips: Mapping[str, Any],
    market_ids: Sequence[str],
) -> dict[str, int]:
    normalized_market_ids = [normalize_market_id(market_id) for market_id in market_ids]
    normalized_weights = {
        normalize_market_id(str(market_id)): int(weight)
        for market_id, weight in target_weights_bips.items()
    }
    validate_target_weights(normalized_weights, set(normalized_market_ids))
    return {
        market_id: normalized_weights.get(market_id, 0)
        for market_id in normalized_market_ids
    }


@dataclass(frozen=True)
class TsStaticPolicyAdapter:
    strategy_variant: StaticVariant = "equal"
    market_ids: tuple[str, ...] = KNOWN_MARKET_IDS
    timeout_seconds: float = DEFAULT_TS_WORKER_TIMEOUT_SECONDS
    worker: TsPolicyWorker | None = field(default=None, compare=False)

    def __call__(self, state: SimulatorState) -> dict[str, int]:
        snapshot = build_canonical_policy_snapshot(state, market_ids=self.market_ids)
        payload = self._get_worker().request(
            strategy_name="static",
            fixture_payload=snapshot,
            variant=self.strategy_variant,
            timeout_seconds=self.timeout_seconds,
        )
        weights = payload.get("targetWeightsBips")
        if not isinstance(weights, Mapping):
            raise RuntimeError("TS canonical runner output is missing targetWeightsBips")
        return _target_weights_to_policy_weights(weights, self.market_ids)

    def _get_worker(self) -> TsPolicyWorker:
        worker = self.worker
        if worker is None:
            worker = TsPolicyWorker(timeout_seconds=self.timeout_seconds)
            object.__setattr__(self, "worker", worker)
        return worker

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()


@dataclass(frozen=True)
class TsRulePolicyAdapter:
    strategy_variant: RuleVariant = "apyTvl"
    market_ids: tuple[str, ...] = KNOWN_MARKET_IDS
    timeout_seconds: float = DEFAULT_TS_WORKER_TIMEOUT_SECONDS
    worker: TsPolicyWorker | None = field(default=None, compare=False)

    def __call__(self, state: SimulatorState) -> dict[str, int]:
        snapshot = build_canonical_policy_snapshot(state, market_ids=self.market_ids)
        payload = self._get_worker().request(
            strategy_name="ruleBased",
            fixture_payload=snapshot,
            variant=self.strategy_variant,
            timeout_seconds=self.timeout_seconds,
        )
        weights = payload.get("targetWeightsBips")
        if not isinstance(weights, Mapping):
            raise RuntimeError("TS canonical runner output is missing targetWeightsBips")
        return _target_weights_to_policy_weights(weights, self.market_ids)

    def _get_worker(self) -> TsPolicyWorker:
        worker = self.worker
        if worker is None:
            worker = TsPolicyWorker(timeout_seconds=self.timeout_seconds)
            object.__setattr__(self, "worker", worker)
        return worker

    def close(self) -> None:
        if self.worker is not None:
            self.worker.close()


def build_external_baseline_policies() -> dict[str, object]:
    shared_worker = TsPolicyWorker(timeout_seconds=DEFAULT_TS_WORKER_TIMEOUT_SECONDS)
    return {
        "ts_static_equal": TsStaticPolicyAdapter(strategy_variant="equal", worker=shared_worker),
        "ts_static_tvl": TsStaticPolicyAdapter(strategy_variant="tvlWeighted", worker=shared_worker),
        "ts_rule_apy": TsRulePolicyAdapter(strategy_variant="apyChasing", worker=shared_worker),
        "ts_rule_apy_tvl": TsRulePolicyAdapter(strategy_variant="apyTvl", worker=shared_worker),
    }
