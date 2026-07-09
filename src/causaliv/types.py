"""Shared types and array helpers for causaliv."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

ArrayLike = Sequence[float] | np.ndarray | pd.Series


def as_1d(a: ArrayLike, *, name: str = "array") -> np.ndarray:
    """Coerce to finite 1-D float64 array."""
    arr = np.asarray(a, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    return arr


def align_arrays(*arrays: ArrayLike, names: Sequence[str] | None = None) -> list[np.ndarray]:
    """Trim all arrays to common finite length (pairwise AND of finite masks)."""
    names = list(names) if names else [f"a{i}" for i in range(len(arrays))]
    converted = [as_1d(a, name=n) for a, n in zip(arrays, names)]
    n = min(len(a) for a in converted)
    if n < 1:
        raise ValueError("no overlapping observations")
    converted = [a[:n] for a in converted]
    mask = np.ones(n, dtype=bool)
    for a in converted:
        mask &= np.isfinite(a)
    if not mask.any():
        raise ValueError("no finite overlapping observations")
    return [a[mask] for a in converted]


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


@dataclass
class CausalEdge:
    """IV-weighted directed edge Z→X→Y summary."""

    source: str
    target: str
    beta_iv: float
    instrument: str
    confidence: float
    method: str = "2sls"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d
