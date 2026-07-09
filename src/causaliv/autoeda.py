"""AutoEDA for causal readiness — Kineteq / LLMIntent-inspired report shape."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from causaliv.morphemes import column_roles_from_names, parse_text_morphemes


@dataclass
class RoleProposal:
    outcome: str | None = None
    treatment: str | None = None
    instruments: list[str] = field(default_factory=list)
    confounders: list[str] = field(default_factory=list)
    time_col: str | None = None
    group_col: str | None = None
    scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EDAReport:
    """Structured AutoEDA report (dict/JSON + markdown) for UI surfaces."""

    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict[str, str]
    missingness: dict[str, float]
    numeric_summary: dict[str, dict[str, float]]
    correlations: dict[str, dict[str, float]]
    temporal_flags: dict[str, bool]
    roles: RoleProposal
    readiness_score: float
    warnings: list[str] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)
    text_hint_morphemes: dict[str, Any] | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["roles"] = self.roles.to_dict()
        return d

    def to_markdown(self) -> str:
        lines = [
            "# Causal AutoEDA report",
            "",
            f"- rows={self.n_rows}, cols={self.n_cols}",
            f"- readiness_score=**{self.readiness_score:.2f}**",
            "",
            "## Proposed roles",
            f"- Y (outcome): `{self.roles.outcome}`",
            f"- X (treatment): `{self.roles.treatment}`",
            f"- Z (instruments): {self.roles.instruments}",
            f"- W (confounders): {self.roles.confounders}",
            "",
        ]
        if self.warnings:
            lines.append("## Warnings")
            for w in self.warnings:
                lines.append(f"- {w}")
            lines.append("")
        if self.suggestions:
            lines.append("## Suggestions")
            for s in self.suggestions:
                lines.append(f"- {s}")
        return "\n".join(lines)


def _is_temporal_name(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("date", "time", "timestamp", "period", "year", "month", "day"))


def _score_column_for_role(name: str, series: pd.Series, role: str) -> float:
    cl = name.lower()
    score = 0.0
    if role == "outcome":
        if any(k in cl for k in ("y", "outcome", "sales", "return", "target", "revenue", "affect")):
            score += 2.0
        if pd.api.types.is_numeric_dtype(series):
            score += 0.5
    elif role == "treatment":
        if any(k in cl for k in ("x", "treat", "campaign", "exposure", "demand", "return")):
            score += 2.0
        if series.nunique(dropna=True) <= 3:
            score += 0.3  # binary treatment hint
    elif role == "instrument":
        if any(k in cl for k in ("z", "instrument", "spy", "vix", "rate", "lag", "random", "iv")):
            score += 2.5
    elif role == "confounder":
        if any(k in cl for k in ("age", "size", "macro", "control", "covar", "sentiment")):
            score += 1.5
    return score


def propose_roles(
    df: pd.DataFrame,
    *,
    text_hint: str | None = None,
) -> RoleProposal:
    """Propose Y/X/Z/W from column names, variation, and optional text morphemes."""
    name_roles = column_roles_from_names(list(df.columns))
    scores_y: dict[str, float] = {}
    scores_x: dict[str, float] = {}
    scores_z: dict[str, float] = {}
    scores_w: dict[str, float] = {}

    for c in df.columns:
        s = df[c]
        scores_y[c] = _score_column_for_role(c, s, "outcome")
        scores_x[c] = _score_column_for_role(c, s, "treatment")
        scores_z[c] = _score_column_for_role(c, s, "instrument")
        scores_w[c] = _score_column_for_role(c, s, "confounder")
        if name_roles.get(c) == "outcome":
            scores_y[c] += 1.5
        if name_roles.get(c) == "treatment":
            scores_x[c] += 1.5
        if name_roles.get(c) == "instrument":
            scores_z[c] += 2.0

    if text_hint:
        morph = parse_text_morphemes(text_hint)
        for fid in morph.outcome_ids:
            for c in df.columns:
                if fid.lower() in c.lower() or morph.factors and any(
                    fid == f.id and f.label.lower() in c.lower() for f in morph.factors
                ):
                    scores_y[c] = scores_y.get(c, 0) + 2.0
        for fid in morph.treatment_ids:
            for c in df.columns:
                if fid.lower() in c.lower():
                    scores_x[c] = scores_x.get(c, 0) + 2.0
        for fid in morph.instrument_ids:
            for c in df.columns:
                if fid.lower() in c.lower() or any(
                    p.lower() in c.lower() for f in morph.factors if f.id == fid for p in f.phrases
                ):
                    scores_z[c] = scores_z.get(c, 0) + 2.0

    def _best(scores: dict[str, float], exclude: set[str]) -> str | None:
        cands = [(c, v) for c, v in scores.items() if c not in exclude and v > 0]
        if not cands:
            # fallback: first numeric not excluded
            for c in df.columns:
                if c not in exclude and pd.api.types.is_numeric_dtype(df[c]):
                    return c
            return None
        cands.sort(key=lambda kv: kv[1], reverse=True)
        return cands[0][0]

    y = _best(scores_y, set())
    x = _best(scores_x, {y} if y else set())
    used = {c for c in (y, x) if c}
    z_sorted = sorted(
        ((c, v) for c, v in scores_z.items() if c not in used and v > 0),
        key=lambda kv: kv[1],
        reverse=True,
    )
    instruments = [c for c, _ in z_sorted[:3]]
    if not instruments:
        for c in df.columns:
            if c not in used and pd.api.types.is_numeric_dtype(df[c]):
                instruments = [c]
                break

    used |= set(instruments)
    confounders = [
        c
        for c, v in sorted(scores_w.items(), key=lambda kv: -kv[1])
        if c not in used and v > 0
    ][:5]

    time_col = next((c for c, r in name_roles.items() if r == "time"), None)
    group_col = next((c for c, r in name_roles.items() if r == "group"), None)

    return RoleProposal(
        outcome=y,
        treatment=x,
        instruments=instruments,
        confounders=confounders,
        time_col=time_col,
        group_col=group_col,
        scores={
            **{f"y:{k}": v for k, v in scores_y.items()},
            **{f"x:{k}": v for k, v in scores_x.items()},
            **{f"z:{k}": v for k, v in scores_z.items()},
        },
    )


def auto_eda(
    df: pd.DataFrame,
    *,
    text_hint: str | None = None,
    max_corr_cols: int = 12,
) -> EDAReport:
    """
    Profile a dataframe for causal analysis readiness.

    Mirrors Kineteq/LLMIntent product shape: one structured report with
    readiness score, warnings, and markdown for UI panels.
    """
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    df = df.copy()
    n_rows, n_cols = df.shape
    dtypes = {c: str(df[c].dtype) for c in df.columns}
    missingness = {c: float(df[c].isna().mean()) for c in df.columns}

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    numeric_summary: dict[str, dict[str, float]] = {}
    for c in numeric_cols:
        s = df[c].dropna()
        if s.empty:
            continue
        numeric_summary[c] = {
            "mean": float(s.mean()),
            "std": float(s.std(ddof=1)) if len(s) > 1 else 0.0,
            "min": float(s.min()),
            "max": float(s.max()),
            "nunique": float(s.nunique()),
        }

    corr_cols = numeric_cols[:max_corr_cols]
    correlations: dict[str, dict[str, float]] = {}
    if len(corr_cols) >= 2:
        cm = df[corr_cols].corr(numeric_only=True)
        for a in cm.columns:
            correlations[a] = {b: float(cm.loc[a, b]) for b in cm.columns if a != b}

    temporal_flags = {c: _is_temporal_name(c) or str(df[c].dtype).startswith("datetime") for c in df.columns}
    roles = propose_roles(df, text_hint=text_hint)

    warnings: list[str] = []
    suggestions: list[str] = []
    score = 1.0

    if n_rows < 30:
        warnings.append(f"Few rows ({n_rows}); IV/DiD estimates will be noisy.")
        score -= 0.25
    if roles.outcome is None or roles.treatment is None:
        warnings.append("Could not confidently propose outcome and treatment columns.")
        score -= 0.3
    if not roles.instruments:
        warnings.append("No instrument candidates found — IV strategy may be unavailable.")
        score -= 0.25
        suggestions.append("Add an exogenous Z column or use DiD if you have treated×post structure.")

    for c, miss in missingness.items():
        if miss > 0.2:
            warnings.append(f"High missingness in `{c}` ({miss:.0%}).")
            score -= 0.05

    # Collinearity Z with Y warning
    if roles.instruments and roles.outcome and roles.instruments[0] in correlations:
        corr_zy = abs(correlations[roles.instruments[0]].get(roles.outcome, 0.0))
        if corr_zy > 0.85:
            warnings.append(
                f"Instrument `{roles.instruments[0]}` highly correlated with outcome "
                f"(|r|={corr_zy:.2f}) — exclusion restriction may be dubious."
            )
            score -= 0.15

    # Weak variation
    if roles.treatment and roles.treatment in numeric_summary:
        if numeric_summary[roles.treatment]["std"] < 1e-8:
            warnings.append(f"Treatment `{roles.treatment}` has near-zero variance.")
            score -= 0.2

    if roles.group_col and (roles.time_col or any(temporal_flags.values())):
        suggestions.append("Panel structure detected — consider DiD / event study.")
    if roles.instruments:
        suggestions.append("Run IV lift with proposed Z→X→Y; validate first-stage F.")

    morph_dict = None
    if text_hint:
        morph_dict = parse_text_morphemes(text_hint).to_dict()

    score = float(max(0.0, min(1.0, score)))
    return EDAReport(
        n_rows=n_rows,
        n_cols=n_cols,
        columns=list(df.columns.astype(str)),
        dtypes=dtypes,
        missingness=missingness,
        numeric_summary=numeric_summary,
        correlations=correlations,
        temporal_flags=temporal_flags,
        roles=roles,
        readiness_score=round(score, 4),
        warnings=warnings,
        suggestions=suggestions,
        text_hint_morphemes=morph_dict,
        meta={"max_corr_cols": max_corr_cols},
    )


# Aliases
profile_dataframe = auto_eda
