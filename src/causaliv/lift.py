"""Causal lift estimation under IV (treatment → outcome)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from causaliv.iv import IVResult, estimate_2sls
from causaliv.types import CausalEdge


@dataclass
class LiftResult:
    """Treatment → outcome causal lift under an instrument."""

    beta_iv: float
    lift: float  # alias of beta_iv (ATE/LATE proxy under IV)
    confidence: float
    se: float
    conf_low: float
    conf_high: float
    first_stage_f: float
    n_obs: int
    instrument: str = "Z"
    treatment: str = "X"
    outcome: str = "Y"
    weak_instrument: bool = False
    edge: CausalEdge | None = None
    iv: IVResult | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if self.edge is not None:
            d["edge"] = self.edge.to_dict()
        if self.iv is not None:
            d["iv"] = self.iv.to_dict()
        return d


def estimate_iv_lift(
    z,
    x,
    y,
    *,
    instrument: str = "Z",
    treatment: str = "X",
    outcome: str = "Y",
    **kwargs: Any,
) -> LiftResult:
    """
    Estimate causal lift of endogenous treatment X on outcome Y using instrument Z.

    Returns LiftResult with β_IV as the primary lift estimate.
    """
    iv = estimate_2sls(
        z,
        x,
        y,
        instrument=instrument,
        endogenous=treatment,
        outcome=outcome,
        **kwargs,
    )
    edge = iv.to_edge()
    return LiftResult(
        beta_iv=iv.beta_iv,
        lift=iv.beta_iv,
        confidence=iv.confidence,
        se=iv.se,
        conf_low=iv.conf_low,
        conf_high=iv.conf_high,
        first_stage_f=iv.first_stage_f,
        n_obs=iv.n_obs,
        instrument=instrument,
        treatment=treatment,
        outcome=outcome,
        weak_instrument=iv.weak_instrument,
        edge=edge,
        iv=iv,
    )


class CausalLiftEstimator:
    """
    Streaming / windowed IV lift estimator (NextFrameSeq-compatible API).

    Maintains rolling histories and returns (beta, confidence) per observation.
    """

    def __init__(self, *, min_cov: float = 1e-6, window: int = 16) -> None:
        self.min_cov = min_cov
        self.window = window
        self._history_x: list[float] = []
        self._history_y: list[float] = []
        self._history_z: list[float] = []

    def observe_pair(self, x: float, y: float, z: float) -> None:
        self._history_x.append(float(x))
        self._history_y.append(float(y))
        self._history_z.append(float(z))

    def beta_iv(self, x: float, y: float, z: float) -> tuple[float, float]:
        self.observe_pair(x, y, z)
        if len(self._history_x) < 2:
            return 0.0, 0.2
        xs = np.array(self._history_x[-self.window :])
        ys = np.array(self._history_y[-self.window :])
        zs = np.array(self._history_z[-self.window :])
        lift = estimate_iv_lift(zs, xs, ys, min_cov=self.min_cov)
        return round(lift.beta_iv, 4), round(lift.confidence, 4)

    def estimate(self) -> LiftResult | None:
        if len(self._history_x) < 3:
            return None
        return estimate_iv_lift(self._history_z, self._history_x, self._history_y)
