"""Data adapters — numpy/pandas in; optional finance helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def arrays_to_frame(
    *,
    z=None,
    x=None,
    y=None,
    treated=None,
    post=None,
    extra: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build a causal dataframe from aligned arrays."""
    data: dict[str, np.ndarray] = {}
    if z is not None:
        data["Z"] = np.asarray(z, dtype=float).reshape(-1)
    if x is not None:
        data["X"] = np.asarray(x, dtype=float).reshape(-1)
    if y is not None:
        data["Y"] = np.asarray(y, dtype=float).reshape(-1)
    if treated is not None:
        data["treated"] = np.asarray(treated, dtype=float).reshape(-1)
    if post is not None:
        data["post"] = np.asarray(post, dtype=float).reshape(-1)
    if extra:
        for k, v in extra.items():
            data[k] = np.asarray(v, dtype=float).reshape(-1)
    if not data:
        return pd.DataFrame()
    n = min(len(v) for v in data.values())
    return pd.DataFrame({k: v[:n] for k, v in data.items()})


def synthetic_iv_dgp(
    n: int = 200,
    *,
    beta: float = 1.5,
    pi: float = 0.8,
    seed: int = 0,
) -> pd.DataFrame:
    """Simple IV DGP: Z → X → Y with confounder U."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=n)
    u = rng.normal(size=n)
    x = pi * z + 0.5 * u + rng.normal(scale=0.3, size=n)
    y = beta * x + 0.7 * u + rng.normal(scale=0.5, size=n)
    return arrays_to_frame(z=z, x=x, y=y, extra={"U": u})
