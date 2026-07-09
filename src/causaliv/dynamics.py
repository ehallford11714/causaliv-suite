"""Dynamics / PDE-style hooks (world-model drift stubs).

Not a full PDE solver — provides a domain-agnostic temporal evolution API
aligned with NextFrameSeq motion drift / physics heuristics so the suite can
route intent→PDE without importing vision stacks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np


@dataclass
class DynamicsResult:
    """Result of a simple state evolution (PDE/drift proxy)."""

    method: str
    states: list[list[float]]
    drift_norms: list[float]
    horizon: int
    damping: float
    summary: str
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evolve_state(
    state0,
    *,
    horizon: int = 5,
    damping: float = 0.92,
    velocity: np.ndarray | None = None,
    force: np.ndarray | None = None,
) -> DynamicsResult:
    """
    Damped discrete dynamics (NextFrameSeq-physics inspired):

        x_{t+1} = x_t + v_t
        v_{t+1} = v_t * d + a_t
    """
    x = np.asarray(state0, dtype=float).reshape(-1)
    v = np.zeros_like(x) if velocity is None else np.asarray(velocity, dtype=float).reshape(-1)
    if v.shape != x.shape:
        v = np.resize(v, x.shape)
    a = np.zeros_like(x) if force is None else np.asarray(force, dtype=float).reshape(-1)
    if a.shape != x.shape:
        a = np.resize(a, x.shape)

    states = [x.tolist()]
    drifts: list[float] = []
    for _ in range(max(1, horizon)):
        x_new = x + v
        v_new = v * float(damping) + a
        drifts.append(float(np.linalg.norm(x_new - x)))
        x, v = x_new, v_new
        states.append(x.tolist())

    return DynamicsResult(
        method="damped_integrator_v1",
        states=states,
        drift_norms=drifts,
        horizon=horizon,
        damping=damping,
        summary=f"Evolved state dim={len(x)} for H={horizon}; final drift={drifts[-1] if drifts else 0:.4f}",
        meta={"final_state": states[-1]},
    )


def series_local_drift(y, *, window: int = 5) -> DynamicsResult:
    """Treat a 1-D series as a state; report rolling mean drift as PDE proxy."""
    y = np.asarray(y, dtype=float).reshape(-1)
    if len(y) < 2:
        return DynamicsResult("series_drift", [y.tolist()], [], 0, 1.0, "insufficient series")
    # state = [level, slope]
    slopes = np.diff(y)
    state0 = np.array([y[-1], slopes[-1] if len(slopes) else 0.0])
    # force toward recent mean slope
    w = min(window, len(slopes)) if len(slopes) else 1
    mean_slope = float(slopes[-w:].mean()) if len(slopes) else 0.0
    return evolve_state(state0, horizon=window, damping=0.9, force=np.array([mean_slope, 0.0]))
