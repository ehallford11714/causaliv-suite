"""Auto data cleanse — Kineteq-inspired operations (mirrored product shape).

No dedicated Kineteq autocleanse package was found on Desktop/research.
Operations below mirror common AutoEDA/AutoML cleanse patterns referenced
across EmotiveVision / LLMIntent / NextFrameSeq workflows:

  - missingness handling (drop / median-mode impute)
  - outlier winsorization / z-score clip
  - dtype coercion (numeric / bool / datetime)
  - duplicate row drops
  - constant-column drop
  - leakage guards (drop columns highly correlated with Y if flagged)
  - panel index / timezone normalize stubs
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

ImputeStrategy = Literal["drop_rows", "median", "mode", "none"]


@dataclass
class CleanseOp:
    op: str
    detail: str
    columns: list[str] = field(default_factory=list)
    n_affected: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CleanseReport:
    n_rows_in: int
    n_rows_out: int
    n_cols_in: int
    n_cols_out: int
    operations: list[CleanseOp] = field(default_factory=list)
    dropped_columns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_rows_in": self.n_rows_in,
            "n_rows_out": self.n_rows_out,
            "n_cols_in": self.n_cols_in,
            "n_cols_out": self.n_cols_out,
            "operations": [o.to_dict() for o in self.operations],
            "dropped_columns": self.dropped_columns,
            "warnings": self.warnings,
        }

    def to_markdown(self) -> str:
        lines = [
            "# AutoCleanse report",
            f"- rows {self.n_rows_in} → {self.n_rows_out}",
            f"- cols {self.n_cols_in} → {self.n_cols_out}",
            "",
            "## Operations",
        ]
        for op in self.operations:
            lines.append(f"- `{op.op}`: {op.detail} (n={op.n_affected})")
        if self.warnings:
            lines.append("")
            lines.append("## Warnings")
            for w in self.warnings:
                lines.append(f"- {w}")
        return "\n".join(lines)


def auto_cleanse(
    df: pd.DataFrame,
    *,
    impute: ImputeStrategy = "median",
    drop_duplicates: bool = True,
    drop_constant: bool = True,
    outlier_z: float | None = 5.0,
    coerce_numeric: bool = True,
    outcome_col: str | None = None,
    leakage_corr: float | None = 0.99,
    time_col: str | None = None,
    max_missing_frac: float = 0.95,
) -> tuple[pd.DataFrame, CleanseReport]:
    """
    Cleanse a dataframe for causal AutoML.

    Returns (cleaned_df, CleanseReport) describing every mutation.
    """
    if not isinstance(df, pd.DataFrame):
        df = pd.DataFrame(df)
    out = df.copy()
    ops: list[CleanseOp] = []
    dropped: list[str] = []
    warnings: list[str] = []
    n_in, c_in = out.shape

    # --- dtype coercion ---
    if coerce_numeric:
        coerced: list[str] = []
        for c in list(out.columns):
            if pd.api.types.is_numeric_dtype(out[c]) or pd.api.types.is_datetime64_any_dtype(out[c]):
                continue
            if out[c].dtype == object or str(out[c].dtype) == "string":
                converted = pd.to_numeric(out[c], errors="coerce")
                # Only accept if majority numeric
                if converted.notna().mean() >= 0.5:
                    n_chg = int((converted.notna() & out[c].notna()).sum())
                    out[c] = converted
                    coerced.append(c)
                    ops.append(CleanseOp("coerce_numeric", f"coerced object→numeric", [c], n_chg))
                else:
                    # try datetime
                    dt = pd.to_datetime(out[c], errors="coerce", utc=True)
                    if dt.notna().mean() >= 0.5:
                        out[c] = dt
                        coerced.append(c)
                        ops.append(CleanseOp("coerce_datetime", "coerced object→datetime(utc)", [c], int(dt.notna().sum())))

    # --- drop near-all-missing columns ---
    for c in list(out.columns):
        miss = float(out[c].isna().mean())
        if miss >= max_missing_frac:
            out = out.drop(columns=[c])
            dropped.append(c)
            ops.append(CleanseOp("drop_high_missing", f"missing={miss:.0%} ≥ {max_missing_frac:.0%}", [c], 1))

    # --- constant columns ---
    if drop_constant:
        for c in list(out.columns):
            if out[c].nunique(dropna=True) <= 1:
                out = out.drop(columns=[c])
                dropped.append(c)
                ops.append(CleanseOp("drop_constant", "≤1 unique value", [c], 1))

    # --- duplicates ---
    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates()
        n_dup = before - len(out)
        if n_dup:
            ops.append(CleanseOp("drop_duplicates", "exact duplicate rows removed", [], n_dup))

    # --- missingness ---
    if impute == "drop_rows":
        before = len(out)
        out = out.dropna()
        n = before - len(out)
        if n:
            ops.append(CleanseOp("drop_na_rows", "dropped rows with any NA", [], n))
    elif impute in ("median", "mode"):
        for c in out.columns:
            n_miss = int(out[c].isna().sum())
            if n_miss == 0:
                continue
            if pd.api.types.is_numeric_dtype(out[c]) and impute == "median":
                fill = out[c].median()
                out[c] = out[c].fillna(fill)
                ops.append(CleanseOp("impute_median", f"fill={fill}", [c], n_miss))
            else:
                mode = out[c].mode(dropna=True)
                fill = mode.iloc[0] if len(mode) else None
                if fill is not None:
                    out[c] = out[c].fillna(fill)
                    ops.append(CleanseOp("impute_mode", f"fill={fill!r}", [c], n_miss))

    # --- outliers (winsorize via z-clip) ---
    if outlier_z is not None and outlier_z > 0:
        for c in out.columns:
            if not pd.api.types.is_numeric_dtype(out[c]):
                continue
            s = out[c].astype(float)
            mu, sd = float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else 0.0
            if sd < 1e-12:
                continue
            z = (s - mu) / sd
            mask = z.abs() > outlier_z
            n_out = int(mask.sum())
            if n_out:
                lo, hi = mu - outlier_z * sd, mu + outlier_z * sd
                out[c] = s.clip(lo, hi)
                ops.append(CleanseOp("winsorize_z", f"z>{outlier_z} clipped to [{lo:.4g},{hi:.4g}]", [c], n_out))

    # --- leakage guard ---
    if outcome_col and outcome_col in out.columns and leakage_corr is not None:
        y = out[outcome_col]
        if pd.api.types.is_numeric_dtype(y):
            for c in list(out.columns):
                if c == outcome_col or not pd.api.types.is_numeric_dtype(out[c]):
                    continue
                # skip likely instruments/treatments by name? still flag extreme corr
                corr = float(out[c].corr(y))
                if np.isfinite(corr) and abs(corr) >= leakage_corr:
                    warnings.append(
                        f"Possible leakage: `{c}` corr with `{outcome_col}` = {corr:.3f} "
                        f"(≥{leakage_corr}). Not auto-dropped — review before IV."
                    )
                    ops.append(CleanseOp("leakage_flag", f"|corr|={abs(corr):.3f}", [c], 1))

    # --- panel / timezone normalize ---
    tc = time_col
    if tc is None:
        for c in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                tc = c
                break
    if tc and tc in out.columns:
        if not pd.api.types.is_datetime64_any_dtype(out[tc]):
            out[tc] = pd.to_datetime(out[tc], errors="coerce", utc=True)
        else:
            # ensure UTC-aware when possible
            try:
                if out[tc].dt.tz is None:
                    out[tc] = out[tc].dt.tz_localize("UTC")
                else:
                    out[tc] = out[tc].dt.tz_convert("UTC")
                ops.append(CleanseOp("timezone_normalize", "datetime → UTC", [tc], len(out)))
            except (TypeError, AttributeError, ValueError):
                warnings.append(f"Could not normalize timezone on `{tc}`.")
        # sort by time for panel readiness
        out = out.sort_values(tc)
        ops.append(CleanseOp("sort_time", f"sorted by `{tc}`", [tc], len(out)))

    report = CleanseReport(
        n_rows_in=n_in,
        n_rows_out=len(out),
        n_cols_in=c_in,
        n_cols_out=out.shape[1],
        operations=ops,
        dropped_columns=dropped,
        warnings=warnings,
    )
    return out.reset_index(drop=True), report
