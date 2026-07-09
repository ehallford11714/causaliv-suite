"""Instrumental variables / 2SLS core (domain-agnostic)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from causaliv.types import CausalEdge, align_arrays  # CausalEdge used in IVResult.to_edge


@dataclass
class IVResult:
    """Result of IV / 2SLS estimation."""

    beta_iv: float
    se: float
    conf_low: float
    conf_high: float
    confidence: float
    n_obs: int
    first_stage_f: float
    first_stage_coef: float
    cov_zx: float
    cov_zy: float
    method: str = "2sls"
    instrument: str = "Z"
    endogenous: str = "X"
    outcome: str = "Y"
    weak_instrument: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_edge(self) -> CausalEdge:
        return CausalEdge(
            source=self.endogenous,
            target=self.outcome,
            beta_iv=self.beta_iv,
            instrument=self.instrument,
            confidence=self.confidence,
            method=self.method,
            meta={
                "first_stage_f": self.first_stage_f,
                "se": self.se,
                "weak_instrument": self.weak_instrument,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _first_stage(z: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    """OLS X ~ Z → (coef, residual_var, F-stat for H0: coef=0)."""
    n = len(z)
    z_c = z - z.mean()
    x_c = x - x.mean()
    denom = float(np.dot(z_c, z_c))
    if denom < 1e-15:
        return 0.0, float(np.var(x_c, ddof=1)) if n > 1 else 0.0, 0.0
    pi = float(np.dot(z_c, x_c) / denom)
    resid = x_c - pi * z_c
    s2 = float(np.dot(resid, resid) / max(n - 2, 1))
    se_pi = np.sqrt(s2 / denom) if denom > 0 else np.inf
    f_stat = (pi / se_pi) ** 2 if se_pi > 0 and np.isfinite(se_pi) else 0.0
    return pi, s2, float(f_stat)


def estimate_2sls(
    z,
    x,
    y,
    *,
    instrument: str = "Z",
    endogenous: str = "X",
    outcome: str = "Y",
    min_cov: float = 1e-8,
    weak_f_threshold: float = 10.0,
    alpha: float = 0.05,
) -> IVResult:
    """
    Classic Wald / just-identified 2SLS:

        β_IV = Cov(Z, Y) / Cov(Z, X)

    Equivalent to 2SLS with single instrument and no exogenous covariates.
    """
    zs, xs, ys = align_arrays(z, x, y, names=("Z", "X", "Y"))
    n = len(zs)
    if n < 3:
        return IVResult(
            beta_iv=0.0,
            se=np.nan,
            conf_low=np.nan,
            conf_high=np.nan,
            confidence=0.1,
            n_obs=n,
            first_stage_f=0.0,
            first_stage_coef=0.0,
            cov_zx=0.0,
            cov_zy=0.0,
            instrument=instrument,
            endogenous=endogenous,
            outcome=outcome,
            weak_instrument=True,
            meta={"reason": "insufficient_obs"},
        )

    z_c, x_c, y_c = zs - zs.mean(), xs - xs.mean(), ys - ys.mean()
    cov_zx = float(np.dot(z_c, x_c) / (n - 1))
    cov_zy = float(np.dot(z_c, y_c) / (n - 1))
    pi, _, f_stat = _first_stage(zs, xs)

    if abs(cov_zx) < min_cov:
        beta = 0.0
        se = np.nan
        conf = 0.15
        weak = True
    else:
        beta = cov_zy / cov_zx
        # Approximate IV SE via delta / 2SLS residual form
        x_hat = pi * z_c
        # second stage on demeaned: y_c ~ x_hat
        denom2 = float(np.dot(x_hat, x_hat))
        if denom2 < 1e-15:
            se = np.nan
        else:
            resid = y_c - beta * x_c
            s2 = float(np.dot(resid, resid) / max(n - 2, 1))
            # Use projected X variance (standard just-ID IV SE approx)
            se = float(np.sqrt(s2 / denom2))
        conf = float(min(0.95, abs(cov_zx) * 5.0 + min(0.4, f_stat / 50.0)))
        weak = f_stat < weak_f_threshold

    if np.isfinite(se) and se > 0:
        zcrit = float(stats.norm.ppf(1 - alpha / 2))
        lo, hi = beta - zcrit * se, beta + zcrit * se
    else:
        lo = hi = float("nan")

    return IVResult(
        beta_iv=round(float(beta), 6),
        se=round(float(se), 6) if np.isfinite(se) else float("nan"),
        conf_low=round(float(lo), 6) if np.isfinite(lo) else float("nan"),
        conf_high=round(float(hi), 6) if np.isfinite(hi) else float("nan"),
        confidence=round(conf, 4),
        n_obs=n,
        first_stage_f=round(f_stat, 4),
        first_stage_coef=round(pi, 6),
        cov_zx=round(cov_zx, 8),
        cov_zy=round(cov_zy, 8),
        instrument=instrument,
        endogenous=endogenous,
        outcome=outcome,
        weak_instrument=weak,
    )


def deep_iv_lift(x_series, y_series, z_series) -> float:
    """Batch Wald IV ratio (compat with NextFrameSeq deep_iv_lift)."""
    try:
        return estimate_2sls(z_series, x_series, y_series).beta_iv
    except ValueError:
        return 0.0
