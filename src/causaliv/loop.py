"""AutoCausalLoop / IVCausalSuite facade."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from causaliv.did import DiDResult, difference_in_differences
from causaliv.lift import LiftResult, estimate_iv_lift
from causaliv.morphemes import MorphemeGraphSpec, parse_text_morphemes
from causaliv.validate import ValidationResult, validate_causal_lift


@dataclass
class LoopReport:
    """End-to-end auto causal loop report."""

    ok: bool
    strategy: str
    summary: str
    morphemes: MorphemeGraphSpec | None = None
    lift: LiftResult | None = None
    did: DiDResult | None = None
    validation: ValidationResult | None = None
    recommendations: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "strategy": self.strategy,
            "summary": self.summary,
            "morphemes": self.morphemes.to_dict() if self.morphemes else None,
            "lift": self.lift.to_dict() if self.lift else None,
            "did": self.did.to_dict() if self.did else None,
            "validation": self.validation.to_dict() if self.validation else None,
            "recommendations": self.recommendations,
            "meta": self.meta,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Causal loop report ({self.strategy})",
            "",
            self.summary,
            "",
        ]
        if self.lift:
            lines += [
                "## IV lift",
                f"- β_IV = **{self.lift.beta_iv}** (conf={self.lift.confidence})",
                f"- first-stage F = {self.lift.first_stage_f}",
                f"- CI = [{self.lift.conf_low}, {self.lift.conf_high}]",
                "",
            ]
        if self.did:
            lines += [
                "## DiD",
                f"- ATT = **{self.did.att}** (se={self.did.se})",
                f"- method = {self.did.method}",
                "",
            ]
        if self.validation:
            lines += [
                "## Validation",
                f"- passed = **{self.validation.passed}** (score={self.validation.score})",
                f"- checks = {self.validation.checks}",
                "",
            ]
            for w in self.validation.warnings:
                lines.append(f"- warning: {w}")
            lines.append("")
        if self.recommendations:
            lines.append("## Recommendations")
            for r in self.recommendations:
                lines.append(f"- {r}")
        return "\n".join(lines)


class AutoCausalLoop:
    """
    Facade: textual morphemes → propose Z/X/Y → IV lift → DiD (if panel) → validate → report.
    """

    def run_arrays(
        self,
        z,
        x,
        y,
        *,
        text: str | None = None,
        treated=None,
        post=None,
        expected_sign: float | None = None,
        bootstrap: int = 0,
        instrument: str = "Z",
        treatment: str = "X",
        outcome: str = "Y",
    ) -> LoopReport:
        morph = parse_text_morphemes(text) if text else None
        if morph and morph.instrument_ids:
            instrument = morph.instrument_ids[0]
        if morph and morph.treatment_ids:
            treatment = morph.treatment_ids[0]
        if morph and morph.outcome_ids:
            outcome = morph.outcome_ids[0]

        lift = estimate_iv_lift(
            z, x, y, instrument=instrument, treatment=treatment, outcome=outcome
        )
        validation = validate_causal_lift(
            z, x, y, expected_sign=expected_sign, bootstrap=bootstrap, instrument=instrument
        )

        did = None
        strategy = "iv_lift"
        if treated is not None and post is not None:
            did = difference_in_differences(y=y, treated=treated, post=post)
            strategy = "iv_lift+did"

        recs: list[str] = []
        if lift.weak_instrument:
            recs.append("Instrument appears weak — consider stronger Z or LIML / many-instrument methods.")
        if not validation.passed:
            recs.append("Validation failed — inspect placebo / first-stage diagnostics before acting.")
        else:
            recs.append("Validation passed — β_IV may be used as a causal lift prior with stated caveats.")
        if did is not None:
            recs.append("DiD ATT available; confirm parallel trends before policy claims.")

        summary = (
            f"AutoCausalLoop[{strategy}]: β_IV={lift.beta_iv:.4f} "
            f"(F={lift.first_stage_f:.2f}, valid={validation.passed})"
        )
        if did is not None:
            summary += f"; DiD ATT={did.att:.4f}"

        return LoopReport(
            ok=validation.passed or abs(lift.beta_iv) > 0,
            strategy=strategy,
            summary=summary,
            morphemes=morph,
            lift=lift,
            did=did,
            validation=validation,
            recommendations=recs,
            meta={"n": lift.n_obs},
        )

    def run_frame(
        self,
        df: pd.DataFrame,
        *,
        z_col: str,
        x_col: str,
        y_col: str,
        text: str | None = None,
        treated_col: str | None = None,
        post_col: str | None = None,
        **kwargs: Any,
    ) -> LoopReport:
        treated = df[treated_col].to_numpy() if treated_col and treated_col in df else None
        post = df[post_col].to_numpy() if post_col and post_col in df else None
        return self.run_arrays(
            df[z_col].to_numpy(),
            df[x_col].to_numpy(),
            df[y_col].to_numpy(),
            text=text,
            treated=treated,
            post=post,
            instrument=z_col,
            treatment=x_col,
            outcome=y_col,
            **kwargs,
        )


class IVCausalSuite(AutoCausalLoop):
    """Alias facade matching suite naming in docs / NextFrameSeq."""

    def info(self) -> dict[str, Any]:
        from causaliv import __version__

        return {
            "package": "causaliv",
            "version": __version__,
            "methods": [
                "estimate_2sls",
                "estimate_iv_lift",
                "difference_in_differences",
                "validate_causal_lift",
                "parse_text_morphemes",
                "auto_cleanse",
                "auto_eda",
                "auto_kpi",
                "hybrid_rotator",
                "auto_analyze",
                "ComprehensiveCausalAutoML",
                "begin_causality_search",
            ],
        }
