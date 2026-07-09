"""causaliv — domain-agnostic IV / causal lift / DiD / AutoEDA / AutoML suite."""

from __future__ import annotations

from causaliv.did import DiDResult, difference_in_differences
from causaliv.iv import IVResult, estimate_2sls
from causaliv.types import CausalEdge
from causaliv.lift import CausalLiftEstimator, LiftResult, estimate_iv_lift
from causaliv.loop import AutoCausalLoop, IVCausalSuite, LoopReport
from causaliv.morphemes import (
    MorphemeFactor,
    MorphemeGraphSpec,
    parse_text_morphemes,
    propose_iv_roles,
)
from causaliv.validate import ValidationResult, validate_causal_lift
from causaliv.autoeda import EDAReport, auto_eda
from causaliv.automl import AutoAnalyzeResult, auto_analyze
from causaliv.auto_cleanse import CleanseReport, auto_cleanse
from causaliv.auto_kpi import KPICatalog, mine_tabular_kpis
from causaliv.hybrid_rotator import CausalIntent, HybridRotator, RotationDecision
from causaliv.suite import ComprehensiveCausalAutoML, SuiteResult, begin_causality_search
from causaliv.insights import InsightReport

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "CausalEdge",
    "IVResult",
    "estimate_2sls",
    "LiftResult",
    "CausalLiftEstimator",
    "estimate_iv_lift",
    "DiDResult",
    "difference_in_differences",
    "ValidationResult",
    "validate_causal_lift",
    "MorphemeFactor",
    "MorphemeGraphSpec",
    "parse_text_morphemes",
    "propose_iv_roles",
    "AutoCausalLoop",
    "IVCausalSuite",
    "LoopReport",
    "EDAReport",
    "auto_eda",
    "AutoAnalyzeResult",
    "auto_analyze",
    "CleanseReport",
    "auto_cleanse",
    "KPICatalog",
    "mine_tabular_kpis",
    "CausalIntent",
    "HybridRotator",
    "RotationDecision",
    "ComprehensiveCausalAutoML",
    "SuiteResult",
    "InsightReport",
    "begin_causality_search",
]
