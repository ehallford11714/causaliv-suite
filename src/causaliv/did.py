"""Difference-in-differences estimators."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class DiDResult:
    """Classic 2×2 or panel DiD estimate."""

    att: float  # average treatment effect on the treated (DiD)
    se: float
    conf_low: float
    conf_high: float
    n_obs: int
    method: str = "classic_2x2"
    pre_treated_mean: float = 0.0
    pre_control_mean: float = 0.0
    post_treated_mean: float = 0.0
    post_control_mean: float = 0.0
    parallel_trends_note: str = (
        "DiD identifies ATT under parallel trends: absent treatment, "
        "treated and control outcome paths would have moved in parallel. "
        "Validate with pre-period event-study / placebo leads when possible."
    )
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def difference_in_differences(
    pre_post_treated_control: dict[str, float] | pd.DataFrame | None = None,
    *,
    pre_treated: float | None = None,
    pre_control: float | None = None,
    post_treated: float | None = None,
    post_control: float | None = None,
    y: np.ndarray | pd.Series | None = None,
    treated: np.ndarray | pd.Series | None = None,
    post: np.ndarray | pd.Series | None = None,
    alpha: float = 0.05,
) -> DiDResult:
    """
    Difference-in-differences.

    Accepts either:
      - dict with keys pre_treated, pre_control, post_treated, post_control
      - keyword cell means
      - microdata vectors y, treated (0/1), post (0/1) for OLS DiD
    """
    if y is not None and treated is not None and post is not None:
        return _did_from_micro(y, treated, post, alpha=alpha)

    cells = _resolve_cells(
        pre_post_treated_control,
        pre_treated=pre_treated,
        pre_control=pre_control,
        post_treated=post_treated,
        post_control=post_control,
    )
    att = (cells["post_treated"] - cells["pre_treated"]) - (
        cells["post_control"] - cells["pre_control"]
    )
    # Analytic SE unavailable from cell means alone — report NaN
    return DiDResult(
        att=round(float(att), 6),
        se=float("nan"),
        conf_low=float("nan"),
        conf_high=float("nan"),
        n_obs=4,
        method="classic_2x2_cell_means",
        pre_treated_mean=cells["pre_treated"],
        pre_control_mean=cells["pre_control"],
        post_treated_mean=cells["post_treated"],
        post_control_mean=cells["post_control"],
    )


def _resolve_cells(
    data: dict[str, float] | pd.DataFrame | None,
    **kwargs: float | None,
) -> dict[str, float]:
    keys = ("pre_treated", "pre_control", "post_treated", "post_control")
    out: dict[str, float] = {}
    if isinstance(data, dict):
        for k in keys:
            if k in data:
                out[k] = float(data[k])
    elif isinstance(data, pd.DataFrame):
        # Expect columns: period (pre/post), group (treated/control), y
        df = data.copy()
        cols = {c.lower(): c for c in df.columns}
        if "y" in cols and "period" in cols and "group" in cols:
            for period, group, key in (
                ("pre", "treated", "pre_treated"),
                ("pre", "control", "pre_control"),
                ("post", "treated", "post_treated"),
                ("post", "control", "post_control"),
            ):
                m = (df[cols["period"]].astype(str).str.lower() == period) & (
                    df[cols["group"]].astype(str).str.lower() == group
                )
                out[key] = float(df.loc[m, cols["y"]].mean()) if m.any() else 0.0
    for k in keys:
        if k not in out and kwargs.get(k) is not None:
            out[k] = float(kwargs[k])  # type: ignore[arg-type]
    missing = [k for k in keys if k not in out]
    if missing:
        raise ValueError(f"DiD missing cell means: {missing}")
    return out


def _did_from_micro(y, treated, post, *, alpha: float = 0.05) -> DiDResult:
    y = np.asarray(y, dtype=float).reshape(-1)
    t = np.asarray(treated, dtype=float).reshape(-1)
    p = np.asarray(post, dtype=float).reshape(-1)
    n = min(len(y), len(t), len(p))
    y, t, p = y[:n], t[:n], p[:n]
    # OLS: y = a + b1*T + b2*P + b3*(T*P)
    interact = t * p
    X = np.column_stack([np.ones(n), t, p, interact])
    try:
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        att = float(beta[3])
        resid = y - X @ beta
        s2 = float(np.dot(resid, resid) / max(n - 4, 1))
        xtx_inv = np.linalg.pinv(X.T @ X)
        se = float(np.sqrt(s2 * xtx_inv[3, 3]))
    except np.linalg.LinAlgError:
        att, se = 0.0, float("nan")

    zcrit = float(stats.norm.ppf(1 - alpha / 2))
    lo = att - zcrit * se if np.isfinite(se) else float("nan")
    hi = att + zcrit * se if np.isfinite(se) else float("nan")

    def _mean(mask: np.ndarray) -> float:
        return float(y[mask].mean()) if mask.any() else 0.0

    return DiDResult(
        att=round(att, 6),
        se=round(se, 6) if np.isfinite(se) else float("nan"),
        conf_low=round(lo, 6) if np.isfinite(lo) else float("nan"),
        conf_high=round(hi, 6) if np.isfinite(hi) else float("nan"),
        n_obs=n,
        method="ols_2x2_micro",
        pre_treated_mean=_mean((t == 1) & (p == 0)),
        pre_control_mean=_mean((t == 0) & (p == 0)),
        post_treated_mean=_mean((t == 1) & (p == 1)),
        post_control_mean=_mean((t == 0) & (p == 1)),
    )


def multi_period_did_stub(
    y: np.ndarray,
    treated: np.ndarray,
    time: np.ndarray,
    *,
    event_time: float | int | None = None,
) -> DiDResult:
    """
    Lightweight multi-period stub: collapses to pre/post around event_time
    (median time if None) then runs classic DiD.
    """
    y = np.asarray(y, dtype=float)
    treated = np.asarray(treated, dtype=float)
    time = np.asarray(time, dtype=float)
    et = float(np.median(time)) if event_time is None else float(event_time)
    post = (time >= et).astype(float)
    res = _did_from_micro(y, treated, post)
    res.method = "multi_period_collapse_stub"
    res.meta = {"event_time": et, "note": "Full event-study leads/lags are on the roadmap."}
    return res
