"""Comprehensive Causal AutoML suite orchestrator + CLI package."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from causaliv.auto_cleanse import CleanseReport, auto_cleanse
from causaliv.auto_kpi import KPICatalog, mine_tabular_kpis
from causaliv.autoeda import EDAReport, auto_eda
from causaliv.automl import AutoAnalyzeResult, auto_analyze
from causaliv.dynamics import DynamicsResult, series_local_drift
from causaliv.hybrid_rotator import HybridRotator, RotationDecision
from causaliv.insights import InsightReport, build_insights
from causaliv.lift import LiftResult
from causaliv.did import DiDResult
from causaliv.validate import ValidationResult


@dataclass
class SuiteResult:
    """End-to-end comprehensive pipeline result."""

    ok: bool
    usecase: str | None
    text_hint: str | None
    rotation: RotationDecision
    cleanse: CleanseReport
    eda: EDAReport
    kpis: KPICatalog
    auto: AutoAnalyzeResult | None
    dynamics: DynamicsResult | None
    insights: InsightReport
    markdown: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "usecase": self.usecase,
            "text_hint": self.text_hint,
            "rotation": self.rotation.to_dict(),
            "cleanse": self.cleanse.to_dict(),
            "eda": self.eda.to_dict(),
            "kpis": self.kpis.to_dict(),
            "auto": self.auto.to_dict() if self.auto else None,
            "dynamics": self.dynamics.to_dict() if self.dynamics else None,
            "insights": self.insights.to_dict(),
            "markdown": self.markdown,
            "meta": self.meta,
        }

    def to_markdown(self) -> str:
        return self.markdown


class ComprehensiveCausalAutoML:
    """
    raw → AutoCleanse → AutoEDA → AutoKPI → HybridRotator → IV/DiD/PDE → insights
    """

    def __init__(self, *, prefer_slm: bool = False, model_key: str = "distilgpt2") -> None:
        self.rotator = HybridRotator(prefer_slm=prefer_slm, model_key=model_key)

    def run(
        self,
        df: pd.DataFrame,
        *,
        text: str | None = None,
        usecase: str | None = None,
        outcome_col: str | None = None,
        bootstrap: int = 0,
        prefer_slm: bool | None = None,
    ) -> SuiteResult:
        if prefer_slm is not None:
            self.rotator.prefer_slm = prefer_slm

        rotation = self.rotator.rotate(text, usecase=usecase)
        route = self.rotator.route_strict(rotation)

        cleaned, cleanse_report = auto_cleanse(df, outcome_col=outcome_col)
        eda = auto_eda(cleaned, text_hint=text)
        kpis = mine_tabular_kpis(cleaned)

        auto_res: AutoAnalyzeResult | None = None
        dynamics: DynamicsResult | None = None
        lift: LiftResult | None = None
        did: DiDResult | None = None
        validation: ValidationResult | None = None

        if not (route["run_kpi_only"] and not (route["run_iv"] or route["run_did"] or route["run_pde"])):
            if route["run_iv"] or route["run_did"] or rotation.branch == "hybrid":
                auto_res = auto_analyze(
                    cleaned,
                    text_hint=text,
                    y_col=outcome_col or eda.roles.outcome,
                    bootstrap=bootstrap,
                )
                lift = auto_res.lift
                did = auto_res.did
                validation = auto_res.validation

            if route["run_pde"]:
                ycol = (auto_res.meta.get("y_col") if auto_res else None) or eda.roles.outcome
                if ycol and ycol in cleaned.columns:
                    dynamics = series_local_drift(cleaned[ycol].to_numpy())
                else:
                    num = cleaned.select_dtypes(include="number")
                    if num.shape[1]:
                        dynamics = series_local_drift(num.iloc[:, 0].to_numpy())

        insights = build_insights(
            intent=rotation.intent.value,
            branch=rotation.branch,
            beta_iv=lift.beta_iv if lift else None,
            first_stage_f=lift.first_stage_f if lift else None,
            att=did.att if did else None,
            validation_passed=validation.passed if validation else None,
            readiness=eda.readiness_score,
            drift_summary=dynamics.summary if dynamics else None,
            extra_findings=[
                f"Cleanse: {cleanse_report.n_rows_in}→{cleanse_report.n_rows_out} rows",
                kpis.summary,
                rotation.rationale,
            ],
        )

        md_parts = [
            "# Comprehensive Causal AutoML",
            "",
            f"Usecase: `{usecase}` · text: {text!r}",
            "",
            "## Rotation",
            f"- intent=`{rotation.intent.value}` branch=`{rotation.branch}` "
            f"conf={rotation.confidence} backend={rotation.backend}",
            f"- {rotation.rationale}",
            "",
            cleanse_report.to_markdown(),
            "",
            eda.to_markdown(),
            "",
            f"## KPIs\n{kpis.summary} ({len(kpis.items)} items)",
            "",
        ]
        if auto_res:
            md_parts.append(auto_res.to_markdown())
            md_parts.append("")
        if dynamics:
            md_parts += ["## Dynamics (PDE proxy)", dynamics.summary, ""]
        md_parts.append(insights.to_markdown())
        markdown = "\n".join(md_parts)

        ok = eda.readiness_score >= 0.3 and (
            (lift is not None and (validation is None or validation.passed or abs(lift.beta_iv) > 0))
            or did is not None
            or dynamics is not None
            or route["run_kpi_only"]
        )

        return SuiteResult(
            ok=bool(ok),
            usecase=usecase,
            text_hint=text,
            rotation=rotation,
            cleanse=cleanse_report,
            eda=eda,
            kpis=kpis,
            auto=auto_res,
            dynamics=dynamics,
            insights=insights,
            markdown=markdown,
            meta={"route": route},
        )


CausalAutoMLSuite = ComprehensiveCausalAutoML


def begin_causality_search(question: str, **kwargs: Any) -> Any:
    """
    Thin hook into CausalSearch when installed.

    Mines the natural-language causal question, hierarchically infills a DAG,
    and returns a CausalSearchReport. Estimation still uses this suite's IV/DiD
    APIs once Z/X/Y data are available.
    """
    try:
        from causalsearch.integrations import begin_causality_search as _search
    except ImportError as exc:
        raise ImportError(
            "causalsearch is not installed. "
            "pip install -e ../CausalSearch  (sibling of CausalIVSuite)"
        ) from exc
    return _search(question, **kwargs)


__all__ = [
    "SuiteResult",
    "ComprehensiveCausalAutoML",
    "CausalAutoMLSuite",
    "begin_causality_search",
]
