from __future__ import annotations

from collections.abc import Mapping


def combine_risk(signals: Mapping[str, float | None], weights: Mapping[str, float]) -> float:
    active = {k: float(v) for k, v in signals.items() if v is not None and weights.get(k, 0.0) > 0}
    total_w = sum(weights[k] for k in active)
    if total_w <= 0:
        return 0.0
    risk = sum(weights[k] * active[k] for k in active) / total_w
    return min(max(risk, 0.0), 1.0)


def effective_weights(available: list[str], weights: Mapping[str, float]) -> dict[str, float]:
    total = sum(weights.get(k, 0.0) for k in available)
    if total <= 0:
        return {k: 0.0 for k in available}
    return {k: weights.get(k, 0.0) / total for k in available}
