"""Built-in synthetic use-case recipes for the comprehensive suite."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from causaliv.adapters import synthetic_iv_dgp
from causaliv.suite import ComprehensiveCausalAutoML, SuiteResult


def finance_equity_frame(n: int = 180, *, seed: int = 7) -> pd.DataFrame:
    """Synthetic equity panel: lagged SPY as Z, residual return as X, forward return as Y."""
    rng = np.random.default_rng(seed)
    spy = rng.normal(scale=0.01, size=n)
    z = np.r_[0.0, spy[:-1]]  # lagged market
    u = rng.normal(scale=0.008, size=n)
    x = 0.6 * z + u + rng.normal(scale=0.005, size=n)
    y = 1.2 * x + 0.5 * u + rng.normal(scale=0.01, size=n)
    return pd.DataFrame(
        {
            "lagged_SPY": z,
            "residual_return": x,
            "forward_return": y,
            "VIX_lag": np.r_[0.0, np.abs(rng.normal(scale=0.02, size=n - 1))],
        }
    )


def marketing_lift_frame(n: int = 200, *, seed: int = 3) -> pd.DataFrame:
    """Campaign IV + DiD-ready marketing synthetic."""
    rng = np.random.default_rng(seed)
    # instrument: random encouragement / eligibility
    z = rng.binomial(1, 0.4, size=n).astype(float)
    treated = (z + rng.normal(size=n) > 0.3).astype(float)
    post = np.array([0.0] * (n // 2) + [1.0] * (n - n // 2))
    base = rng.normal(10, 2, size=n)
    y = base + 1.5 * treated * post + 0.4 * z + rng.normal(scale=1.0, size=n)
    demand = 0.7 * z + 0.3 * treated + rng.normal(scale=0.2, size=n)
    return pd.DataFrame(
        {
            "eligibility": z,
            "campaign": treated,
            "demand": demand,
            "sales": y,
            "treated": treated,
            "post": post,
        }
    )


def policy_did_frame(n_units: int = 40, t_pre: int = 5, t_post: int = 5, *, seed: int = 11) -> pd.DataFrame:
    """Classic synthetic panel DiD."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_units):
        treated = 1.0 if i < n_units // 2 else 0.0
        unit_fe = rng.normal()
        for t in range(t_pre + t_post):
            post = 1.0 if t >= t_pre else 0.0
            y = unit_fe + 0.3 * t + 2.0 * treated * post + rng.normal(scale=0.5)
            rows.append({"unit": i, "time": t, "treated": treated, "post": post, "outcome": y})
    return pd.DataFrame(rows)


def vision_affect_frame(n: int = 120, *, seed: int = 5) -> pd.DataFrame:
    """Synthetic face KPI → affect proxy (NextFrameSeq-aligned concepts)."""
    rng = np.random.default_rng(seed)
    # instrument: lagged momentum / gravity-like exogenous
    z = rng.normal(size=n) * 0.1 + 0.0981
    momentum = 0.7 * z + rng.normal(scale=0.05, size=n)
    # confounder: lighting
    lighting = rng.normal(size=n)
    affect = 1.1 * momentum + 0.4 * lighting + rng.normal(scale=0.1, size=n)
    stability = 0.5 - 0.3 * np.abs(momentum) + rng.normal(scale=0.05, size=n)
    return pd.DataFrame(
        {
            "gravity_z": z,
            "momentum": momentum,
            "affect": affect,
            "stability": stability,
            "lighting": lighting,
        }
    )


USECASES: dict[str, dict[str, Any]] = {
    "finance": {
        "builder": finance_equity_frame,
        "text": "instrument lagged market SPY affects residual return then forward return",
        "outcome": "forward_return",
    },
    "marketing": {
        "builder": marketing_lift_frame,
        "text": "eligibility instrument campaign treatment demand sales lift difference in differences",
        "outcome": "sales",
    },
    "policy": {
        "builder": policy_did_frame,
        "text": "policy panel difference in differences treated vs control parallel trends",
        "outcome": "outcome",
    },
    "vision": {
        "builder": vision_affect_frame,
        "text": "gravity instrument momentum treatment affect outcome dynamics world-model drift",
        "outcome": "affect",
    },
    "generic_iv": {
        "builder": lambda: synthetic_iv_dgp(200),
        "text": "instrument Z endogenous treatment X outcome Y identify causal lift",
        "outcome": "Y",
    },
}


def run_usecase(
    name: str,
    *,
    text: str | None = None,
    prefer_slm: bool = False,
    **builder_kwargs: Any,
) -> SuiteResult:
    key = name.lower().strip()
    if key not in USECASES:
        raise KeyError(f"Unknown usecase {name!r}. Available: {list(USECASES)}")
    spec = USECASES[key]
    df = spec["builder"](**builder_kwargs) if builder_kwargs else spec["builder"]()
    suite = ComprehensiveCausalAutoML(prefer_slm=prefer_slm)
    return suite.run(df, text=text or spec["text"], usecase=key, outcome_col=spec.get("outcome"))
