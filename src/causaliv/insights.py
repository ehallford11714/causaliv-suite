"""Insight generation — structured findings for UI / reports."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class InsightReport:
    """Auto-generated insights from the comprehensive causal suite."""

    headline: str
    key_findings: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    recommended_actions: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)
    branch: str = "hybrid"
    intent: str = "unknown"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_markdown(self) -> str:
        lines = [
            f"# Insights — {self.headline}",
            "",
            f"- intent: `{self.intent}` · branch: `{self.branch}`",
            "",
            "## Key findings",
        ]
        for f in self.key_findings:
            lines.append(f"- {f}")
        if self.metrics:
            lines += ["", "## Metrics"]
            for k, v in self.metrics.items():
                lines.append(f"- {k}: {v}")
        if self.recommended_actions:
            lines += ["", "## Recommended actions"]
            for a in self.recommended_actions:
                lines.append(f"- {a}")
        if self.caveats:
            lines += ["", "## Caveats"]
            for c in self.caveats:
                lines.append(f"- {c}")
        return "\n".join(lines)


def build_insights(
    *,
    intent: str,
    branch: str,
    beta_iv: float | None = None,
    first_stage_f: float | None = None,
    att: float | None = None,
    validation_passed: bool | None = None,
    readiness: float | None = None,
    drift_summary: str | None = None,
    extra_findings: list[str] | None = None,
) -> InsightReport:
    findings: list[str] = list(extra_findings or [])
    metrics: dict[str, float] = {}
    actions: list[str] = []
    caveats: list[str] = [
        "Observational identification assumptions are not proven by software alone.",
        "Report estimates with diagnostics; avoid causal language without design justification.",
    ]

    if beta_iv is not None:
        metrics["beta_iv"] = float(beta_iv)
        findings.append(f"IV causal lift β_IV = {beta_iv:.4f}")
    if first_stage_f is not None:
        metrics["first_stage_f"] = float(first_stage_f)
        if first_stage_f < 10:
            caveats.append(f"Weak instrument risk: first-stage F={first_stage_f:.2f} < 10.")
            actions.append("Seek stronger instruments or report LIML / weak-IV robust intervals (roadmap).")
        else:
            findings.append(f"First-stage F={first_stage_f:.2f} clears conventional weak-IV threshold.")
    if att is not None:
        metrics["did_att"] = float(att)
        findings.append(f"DiD ATT = {att:.4f}")
        actions.append("Validate parallel trends with pre-period event-study leads.")
    if validation_passed is not None:
        metrics["validation_passed"] = 1.0 if validation_passed else 0.0
        findings.append("Validation passed." if validation_passed else "Validation failed — inspect placebo/F-stat.")
    if readiness is not None:
        metrics["readiness_score"] = float(readiness)
    if drift_summary:
        findings.append(f"Dynamics: {drift_summary}")

    if branch in ("iv", "lift") or intent in ("iv_identify", "treatment_lift"):
        actions.append("Treat β_IV as LATE/Wald estimand under instrument validity.")
    if branch == "pde" or intent == "dynamics_pde":
        actions.append("Use dynamics rollout for forecasting; do not interpret drift as causal ATT without IV/DiD.")
    if branch == "did":
        actions.append("Prefer DiD ATT for policy/panel claims; document treatment timing.")
    if not actions:
        actions.append("Improve data readiness (Z/X/Y or treated×post) before decisioning.")

    headline = f"{intent} → {branch}"
    if beta_iv is not None:
        headline = f"β_IV={beta_iv:.3f} ({intent}→{branch})"
    elif att is not None:
        headline = f"ATT={att:.3f} ({intent}→{branch})"

    return InsightReport(
        headline=headline,
        key_findings=findings,
        metrics=metrics,
        recommended_actions=actions,
        caveats=caveats,
        branch=branch,
        intent=intent,
    )
