"""Auto KPI / data mining — tabular KPIs + optional NextFrameSeq vision hooks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class KPIItem:
    id: str
    value: float
    kind: str  # distribution | temporal | association | vision | custom
    description: str = ""
    column: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class KPICatalog:
    """Morpheme-like KPI catalog for causal / AutoML stages."""

    items: list[KPIItem]
    domain: str = "tabular"
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "items": [i.to_dict() for i in self.items],
            "domain": self.domain,
            "summary": self.summary,
            "by_id": {i.id: i.value for i in self.items},
        }

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([i.to_dict() for i in self.items])


def mine_tabular_kpis(df: pd.DataFrame, *, max_cols: int = 20) -> KPICatalog:
    """Mine distribution / association KPIs from a dataframe (no network)."""
    items: list[KPIItem] = []
    n = len(df)
    items.append(KPIItem("n_rows", float(n), "distribution", "Row count"))
    items.append(KPIItem("n_cols", float(df.shape[1]), "distribution", "Column count"))

    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])][:max_cols]
    for c in numeric:
        s = df[c].dropna().astype(float)
        if s.empty:
            continue
        items.append(KPIItem(f"{c}__mean", float(s.mean()), "distribution", f"Mean of {c}", c))
        items.append(KPIItem(f"{c}__std", float(s.std(ddof=1)) if len(s) > 1 else 0.0, "distribution", f"Std of {c}", c))
        items.append(
            KPIItem(
                f"{c}__cv",
                float(s.std(ddof=1) / abs(s.mean())) if abs(s.mean()) > 1e-12 and len(s) > 1 else 0.0,
                "distribution",
                f"Coef of variation {c}",
                c,
            )
        )
        # temporal-ish: lag-1 autocorr if ordered
        if len(s) >= 5:
            a = s.to_numpy()
            ac = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if np.std(a[:-1]) > 1e-12 else 0.0
            items.append(KPIItem(f"{c}__acf1", ac if np.isfinite(ac) else 0.0, "temporal", f"Lag-1 autocorr {c}", c))

    # pairwise |corr| summary among first few numerics
    if len(numeric) >= 2:
        cm = df[numeric[:8]].corr(numeric_only=True).abs()
        # mean off-diagonal
        mask = ~np.eye(len(cm), dtype=bool)
        mean_abs = float(cm.to_numpy()[mask].mean()) if mask.any() else 0.0
        items.append(KPIItem("mean_abs_corr", mean_abs, "association", "Mean |corr| among numeric cols"))
        # max pair
        max_pair = 0.0
        pair_name = ""
        vals = cm.to_numpy().copy()
        np.fill_diagonal(vals, 0.0)
        if vals.size:
            idx = np.unravel_index(np.nanargmax(vals), vals.shape)
            max_pair = float(vals[idx])
            pair_name = f"{cm.index[idx[0]]}~{cm.columns[idx[1]]}"
        items.append(
            KPIItem("max_abs_corr", max_pair, "association", f"Max |corr| pair {pair_name}", meta={"pair": pair_name})
        )

    missing = float(df.isna().mean().mean()) if n and df.shape[1] else 0.0
    items.append(KPIItem("missing_frac", missing, "distribution", "Mean column missingness"))

    summary = f"Tabular KPI mine: {len(items)} KPIs over {len(numeric)} numeric cols, n={n}."
    return KPICatalog(items=items, domain="tabular", summary=summary)


def mine_vision_kpis(bgr: np.ndarray, *, face_detected: bool = False) -> KPICatalog:
    """
    Optional vision KPI mining via NextFrameSeq KPIMiner when installed.
    Falls back to lightweight numpy stats if nextframeseq/cv2 unavailable.
    """
    try:
        from nextframeseq.kpi.miner import KPIMiner  # type: ignore

        miner = KPIMiner()
        kpi = miner.mine(bgr, face_detected=face_detected)
        d = kpi.to_dict() if hasattr(kpi, "to_dict") else dict(kpi.__dict__)
        items = [
            KPIItem(k, float(v), "vision", f"Frame KPI {k}", meta={"source": "nextframeseq.KPIMiner"})
            for k, v in d.items()
            if isinstance(v, (int, float))
        ]
        return KPICatalog(items=items, domain="vision", summary="NextFrameSeq KPIMiner frame KPIs")
    except Exception:
        # Lightweight fallback (no cv2 required)
        arr = np.asarray(bgr, dtype=float)
        if arr.ndim == 3:
            gray = arr.mean(axis=2)
        else:
            gray = arr
        items = [
            KPIItem("luminance_mean", float(gray.mean() / 255.0), "vision", "Mean luminance"),
            KPIItem("luminance_std", float(gray.std() / 255.0), "vision", "Std luminance"),
            KPIItem("face_ratio", 0.15 if face_detected else 0.0, "vision", "Face presence proxy"),
        ]
        return KPICatalog(items=items, domain="vision", summary="Fallback vision KPIs (numpy)")


def kpis_to_morpheme_weights(catalog: KPICatalog) -> dict[str, float]:
    """Map KPI catalog to morpheme-like activation weights in [0,1]-ish."""
    out: dict[str, float] = {}
    for item in catalog.items:
        v = item.value
        if not np.isfinite(v):
            continue
        # squash large magnitudes
        out[item.id] = float(np.tanh(abs(v)))
    return out
