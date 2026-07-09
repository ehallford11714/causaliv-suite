"""SLM hybrid rotator — intent analysis → strict IV vs PDE (and related) routing.

Search notes (Desktop/research):
  - No package named HybridRotator / hybrid_rotator / slm_rotator was found.
  - Closest SLM surface: `llmintent.benchmark.slm_registry` (gpt2, distilgpt2, …)
    and LLMIntent live intent pipeline (analyze_prompt / IntentTrace).
  - NextFrameSeq provides PDE-like *dynamics* via motion drift / physics heuristics,
    not a classical PDE solver.

This module:
  1. Rule-based intent rotator (always available)
  2. Optional SLM/LLMIntent adapter when `causaliv[slm]` / llmintent installed
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Literal

Branch = Literal["iv", "pde", "did", "lift", "kpi_explore", "hybrid"]


class CausalIntent(str, Enum):
    IV_IDENTIFY = "iv_identify"
    TREATMENT_LIFT = "treatment_lift"
    PANEL_DID = "panel_did"
    DYNAMICS_PDE = "dynamics_pde"
    KPI_EXPLORE = "kpi_explore"
    UNKNOWN = "unknown"


@dataclass
class RotationDecision:
    intent: CausalIntent
    branch: Branch
    confidence: float
    rationale: str
    scores: dict[str, float] = field(default_factory=dict)
    backend: str = "rule"
    strict_iv: bool = False
    use_pde: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["intent"] = self.intent.value
        return d


# Intent phrase → (intent, weight)
_INTENT_RULES: list[tuple[re.Pattern[str], CausalIntent, float]] = [
    (re.compile(r"\b(instrument|2sls|iv\b|endogenous|exclusion|wald)\b", re.I), CausalIntent.IV_IDENTIFY, 2.5),
    (re.compile(r"\b(causal\s*lift|uplift|treatment\s*effect|ate|late)\b", re.I), CausalIntent.TREATMENT_LIFT, 2.2),
    (re.compile(r"\b(diff(?:erence)?[- ]?in[- ]?diff|did\b|parallel\s*trends|event\s*study)\b", re.I), CausalIntent.PANEL_DID, 2.4),
    (re.compile(r"\b(pde|dynamics|world[- ]?model|drift|physics|evolut|forecast\s*path|npe)\b", re.I), CausalIntent.DYNAMICS_PDE, 2.5),
    (re.compile(r"\b(kpi|explor|profile|eda|descriptive|mine\s*data)\b", re.I), CausalIntent.KPI_EXPLORE, 1.8),
    (re.compile(r"\b(identify|identification|exogenous\s*shock)\b", re.I), CausalIntent.IV_IDENTIFY, 1.6),
    (re.compile(r"\b(panel|pre[- ]?post|treated\s*vs\s*control)\b", re.I), CausalIntent.PANEL_DID, 1.5),
    (re.compile(r"\b(next[- ]?frame|motion|heatmap|organic)\b", re.I), CausalIntent.DYNAMICS_PDE, 1.7),
]


_INTENT_TO_BRANCH: dict[CausalIntent, Branch] = {
    CausalIntent.IV_IDENTIFY: "iv",
    CausalIntent.TREATMENT_LIFT: "lift",
    CausalIntent.PANEL_DID: "did",
    CausalIntent.DYNAMICS_PDE: "pde",
    CausalIntent.KPI_EXPLORE: "kpi_explore",
    CausalIntent.UNKNOWN: "hybrid",
}


def rule_based_intent(text: str | None, *, usecase: str | None = None) -> RotationDecision:
    """Deterministic hybrid rotator using phrase rules + use-case prior."""
    text = (text or "").strip()
    scores: dict[str, float] = {i.value: 0.0 for i in CausalIntent if i != CausalIntent.UNKNOWN}

    for pat, intent, w in _INTENT_RULES:
        if text and pat.search(text):
            scores[intent.value] = scores.get(intent.value, 0.0) + w

    # Use-case priors
    uc = (usecase or "").lower()
    if uc in ("finance", "finance_equity"):
        scores[CausalIntent.IV_IDENTIFY.value] += 1.2
        scores[CausalIntent.TREATMENT_LIFT.value] += 0.8
    elif uc in ("marketing", "marketing_lift"):
        scores[CausalIntent.TREATMENT_LIFT.value] += 1.0
        scores[CausalIntent.PANEL_DID.value] += 1.0
    elif uc in ("policy", "policy_did"):
        scores[CausalIntent.PANEL_DID.value] += 1.5
    elif uc in ("vision", "vision_affect"):
        scores[CausalIntent.DYNAMICS_PDE.value] += 1.5
        scores[CausalIntent.KPI_EXPLORE.value] += 0.5

    if not any(scores.values()):
        intent = CausalIntent.UNKNOWN
        conf = 0.25
        rationale = "No intent phrases matched; defaulting to hybrid (EDA→IV if Z/X/Y else explore)."
    else:
        intent = CausalIntent(max(scores, key=lambda k: scores[k]))
        total = sum(scores.values()) or 1.0
        conf = float(min(0.95, scores[intent.value] / total + 0.2))
        rationale = f"Rule rotator selected {intent.value} from phrase/use-case scores."

    branch = _INTENT_TO_BRANCH[intent]
    strict_iv = intent in (CausalIntent.IV_IDENTIFY, CausalIntent.TREATMENT_LIFT)
    use_pde = intent == CausalIntent.DYNAMICS_PDE
    # Hybrid when both IV and PDE cues present
    if scores.get(CausalIntent.IV_IDENTIFY.value, 0) > 0 and scores.get(CausalIntent.DYNAMICS_PDE.value, 0) > 0:
        if abs(scores[CausalIntent.IV_IDENTIFY.value] - scores[CausalIntent.DYNAMICS_PDE.value]) < 0.5:
            branch = "hybrid"
            rationale += " IV and PDE cues co-present → hybrid branch."
            strict_iv = True
            use_pde = True

    return RotationDecision(
        intent=intent,
        branch=branch,
        confidence=round(conf, 4),
        rationale=rationale,
        scores={k: round(v, 4) for k, v in scores.items()},
        backend="rule",
        strict_iv=strict_iv,
        use_pde=use_pde,
    )


def try_slm_intent(text: str, *, model_key: str = "distilgpt2") -> RotationDecision | None:
    """
    Optional SLM path via llmintent SLM registry + lightweight keyword probe.

    Full HF generation is optional; if transformers/llmintent unavailable, returns None.
    """
    if not text.strip():
        return None
    try:
        from llmintent.benchmark.slm_registry import get_slm  # type: ignore

        slm = get_slm(model_key)
    except Exception:
        slm = None

    # Prefer rule scores but tag backend if registry present
    base = rule_based_intent(text)
    if slm is not None:
        base.backend = f"slm_registry:{slm.key}"
        base.meta["hf_name"] = slm.hf_name
        base.meta["params_m"] = slm.params_m
        base.rationale += f" SLM registry available ({slm.hf_name}); rule scores retained (no weight load)."
        return base

    # Try transformers zero-shot style is too heavy; skip
    return None


class HybridRotator:
    """
    Hybrid rotator facade.

    Uses rule-based intent always; optionally annotates with LLMIntent SLM registry.
    Strict routing:
      - iv_identify / treatment_lift → IV branch (strict identification)
      - dynamics_pde → PDE / drift / world-model hooks
      - panel_did → DiD
      - kpi_explore → EDA/KPI only
    """

    def __init__(self, *, prefer_slm: bool = False, model_key: str = "distilgpt2") -> None:
        self.prefer_slm = prefer_slm
        self.model_key = model_key

    def rotate(self, text: str | None = None, *, usecase: str | None = None) -> RotationDecision:
        if self.prefer_slm and text:
            slm_dec = try_slm_intent(text, model_key=self.model_key)
            if slm_dec is not None:
                # Merge use-case prior lightly
                if usecase:
                    prior = rule_based_intent(text, usecase=usecase)
                    if prior.intent != CausalIntent.UNKNOWN and prior.confidence > slm_dec.confidence:
                        return prior
                return slm_dec
        return rule_based_intent(text, usecase=usecase)

    def route_strict(self, decision: RotationDecision) -> dict[str, Any]:
        """Return executable route flags for the suite orchestrator."""
        return {
            "run_iv": decision.branch in ("iv", "lift", "hybrid") or decision.strict_iv,
            "run_did": decision.branch in ("did", "hybrid") or decision.intent == CausalIntent.PANEL_DID,
            "run_pde": decision.use_pde or decision.branch in ("pde", "hybrid"),
            "run_kpi_only": decision.branch == "kpi_explore",
            "strict_iv": decision.strict_iv,
        }
