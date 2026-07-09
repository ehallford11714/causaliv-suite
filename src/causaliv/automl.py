"""AutoML-style causal analysis — strategy search under causal constraints."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from causaliv.autoeda import EDAReport, auto_eda
from causaliv.did import DiDResult, difference_in_differences
from causaliv.lift import LiftResult, estimate_iv_lift
from causaliv.loop import LoopReport
from causaliv.morphemes import parse_text_morphemes
from causaliv.validate import ValidationResult, validate_causal_lift

Strategy = Literal["iv", "did", "iv+did", "none"]


@dataclass
class StrategyCandidate:
    name: Strategy
    score: float
    reason: str
    result: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AutoAnalyzeResult:
    """Ranked causal AutoML result (Kineteq-style unified report)."""

    ok: bool
    recommended: Strategy
    readiness_score: float
    eda: EDAReport
    candidates: list[StrategyCandidate]
    lift: LiftResult | None = None
    did: DiDResult | None = None
    validation: ValidationResult | None = None
    loop: LoopReport | None = None
    action: str = ""
    markdown: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "recommended": self.recommended,
            "readiness_score": self.readiness_score,
            "eda": self.eda.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "lift": self.lift.to_dict() if self.lift else None,
            "did": self.did.to_dict() if self.did else None,
            "validation": self.validation.to_dict() if self.validation else None,
            "loop": self.loop.to_dict() if self.loop else None,
            "action": self.action,
            "markdown": self.markdown,
            "meta": self.meta,
        }

    def to_markdown(self) -> str:
        return self.markdown or self._build_markdown()

    def _build_markdown(self) -> str:
        lines = [
            "# Auto causal analysis",
            "",
            f"- recommended=**{self.recommended}**",
            f"- readiness={self.readiness_score:.2f}",
            f"- action: {self.action}",
            "",
            self.eda.to_markdown(),
            "",
            "## Ranked strategies",
        ]
        for c in self.candidates:
            lines.append(f"- `{c.name}` score={c.score:.2f} — {c.reason}")
        if self.lift:
            lines += ["", f"## IV lift: β={self.lift.beta_iv} F={self.lift.first_stage_f}"]
        if self.did:
            lines += ["", f"## DiD ATT: {self.did.att}"]
        if self.validation:
            lines += ["", f"## Validation passed={self.validation.passed} score={self.validation.score}"]
        return "\n".join(lines)


def _select_strategy(eda: EDAReport) -> list[tuple[Strategy, float, str]]:
    """Policy: choose IV vs DiD vs both from readiness signals."""
    ranked: list[tuple[Strategy, float, str]] = []
    has_iv = bool(eda.roles.instruments and eda.roles.treatment and eda.roles.outcome)
    has_did = bool(eda.roles.group_col) and (
        eda.roles.time_col is not None or any(eda.temporal_flags.values())
    )
    # Also detect treated/post columns by name
    cols_l = [c.lower() for c in eda.columns]
    if "treated" in cols_l and "post" in cols_l:
        has_did = True

    if has_iv:
        ranked.append(("iv", 0.7 + 0.3 * eda.readiness_score, "Z/X/Y columns available for 2SLS"))
    if has_did:
        ranked.append(("did", 0.65 + 0.25 * eda.readiness_score, "treated×post / panel structure"))
    if has_iv and has_did:
        ranked.append(("iv+did", 0.75 + 0.2 * eda.readiness_score, "Both IV and DiD feasible"))
    if not ranked:
        ranked.append(("none", 0.1, "Insufficient structure for IV or DiD"))
    ranked.sort(key=lambda t: t[1], reverse=True)
    return ranked


def auto_analyze(
    df: pd.DataFrame,
    *,
    text_hint: str | None = None,
    z_col: str | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    treated_col: str | None = None,
    post_col: str | None = None,
    bootstrap: int = 0,
    expected_sign: float | None = None,
) -> AutoAnalyzeResult:
    """
    AutoEDA → textual morphemes → select strategy → fit → validate → ranked report.

    Pluggable backends: default OLS/2SLS (numpy); sklearn optional later.
    """
    eda = auto_eda(df, text_hint=text_hint)
    roles = eda.roles
    z_col = z_col or (roles.instruments[0] if roles.instruments else None)
    x_col = x_col or roles.treatment
    y_col = y_col or roles.outcome

    # Resolve treated/post
    if treated_col is None:
        for c in df.columns:
            if c.lower() in ("treated", "treat", "group"):
                treated_col = c
                break
    if post_col is None:
        for c in df.columns:
            if c.lower() in ("post", "after", "period_post"):
                post_col = c
                break

    if text_hint:
        parse_text_morphemes(text_hint)  # side-effect: enrich reasoning path via eda already

    policy = _select_strategy(eda)
    candidates: list[StrategyCandidate] = []
    lift = did = validation = None
    loop = None

    for name, score, reason in policy:
        payload: dict[str, Any] = {}
        if name in ("iv", "iv+did") and z_col and x_col and y_col:
            try:
                lift = estimate_iv_lift(df[z_col], df[x_col], df[y_col], instrument=z_col, treatment=x_col, outcome=y_col)
                validation = validate_causal_lift(
                    df[z_col],
                    df[x_col],
                    df[y_col],
                    bootstrap=bootstrap,
                    expected_sign=expected_sign,
                    instrument=z_col,
                )
                # Re-score with validation
                score = score * (0.5 + 0.5 * validation.score)
                if lift.weak_instrument:
                    score *= 0.7
                    reason += f"; weak F={lift.first_stage_f:.1f}"
                payload = {"beta_iv": lift.beta_iv, "f": lift.first_stage_f, "valid": validation.passed}
            except Exception as exc:  # noqa: BLE001
                score *= 0.2
                reason += f"; IV failed: {exc}"
        if name in ("did", "iv+did") and treated_col and post_col and y_col:
            try:
                did = difference_in_differences(
                    y=df[y_col].to_numpy(),
                    treated=df[treated_col].to_numpy(),
                    post=df[post_col].to_numpy(),
                )
                payload["att"] = did.att
            except Exception as exc:  # noqa: BLE001
                score *= 0.2
                reason += f"; DiD failed: {exc}"
        candidates.append(StrategyCandidate(name=name, score=round(score, 4), reason=reason, result=payload))

    candidates.sort(key=lambda c: c.score, reverse=True)
    recommended: Strategy = candidates[0].name if candidates else "none"

    # Build loop report when IV path exists
    if z_col and x_col and y_col and recommended != "none":
        from causaliv.loop import AutoCausalLoop

        loop = AutoCausalLoop().run_frame(
            df,
            z_col=z_col,
            x_col=x_col,
            y_col=y_col,
            text=text_hint,
            treated_col=treated_col,
            post_col=post_col,
            bootstrap=bootstrap,
            expected_sign=expected_sign,
        )

    if recommended == "iv":
        action = "Use β_IV as causal lift; report first-stage F and validation checks."
    elif recommended == "did":
        action = "Use DiD ATT; verify parallel trends / pre-period placebos."
    elif recommended == "iv+did":
        action = "Report both IV lift and DiD ATT; prefer the design matching your identification story."
    else:
        action = "Collect clearer Z or treated×post structure before causal claims."

    result = AutoAnalyzeResult(
        ok=recommended != "none" and eda.readiness_score >= 0.4,
        recommended=recommended,
        readiness_score=eda.readiness_score,
        eda=eda,
        candidates=candidates,
        lift=lift,
        did=did,
        validation=validation,
        loop=loop,
        action=action,
        meta={"z_col": z_col, "x_col": x_col, "y_col": y_col, "treated_col": treated_col, "post_col": post_col},
    )
    result.markdown = result._build_markdown()
    return result
