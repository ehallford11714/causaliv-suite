"""Textual morpheme-guided IV graph / role construction."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from causaliv.types import CausalEdge


@dataclass
class MorphemeFactor:
    """A structured causal factor extracted from text."""

    id: str
    label: str
    role: str  # instrument | treatment | outcome | confounder | context
    weight: float = 1.0
    phrases: list[str] = field(default_factory=list)
    domain: str = "generic"
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MorphemeGraphSpec:
    """Proposed IV graph from textual morphemes."""

    factors: list[MorphemeFactor]
    edges: list[CausalEdge]
    instrument_ids: list[str]
    treatment_ids: list[str]
    outcome_ids: list[str]
    confounder_ids: list[str]
    text: str = ""
    matched_rules: list[str] = field(default_factory=list)
    reasoning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "factors": [f.to_dict() for f in self.factors],
            "edges": [e.to_dict() for e in self.edges],
            "instrument_ids": self.instrument_ids,
            "treatment_ids": self.treatment_ids,
            "outcome_ids": self.outcome_ids,
            "confounder_ids": self.confounder_ids,
            "text": self.text,
            "matched_rules": self.matched_rules,
            "reasoning": self.reasoning,
        }


# Phrase rules: (pattern, role, factor_id, label, domain)
_ROLE_RULES: list[tuple[re.Pattern[str], str, str, str, str]] = [
    # Instruments Z
    (re.compile(r"\b(instrument|iv|exogenous|z[_-]?var)\b", re.I), "instrument", "instrument", "instrument", "generic"),
    (re.compile(r"\b(interest\s*rate|fed\s*rate|policy\s*rate)\b", re.I), "instrument", "rate", "interest_rate", "finance"),
    (re.compile(r"\b(vix|volatility\s*index|fear\s*index)\b", re.I), "instrument", "vix", "vix", "finance"),
    (re.compile(r"\b(market|spy|benchmark|sector\s*etf)\b", re.I), "instrument", "market", "market_factor", "finance"),
    (re.compile(r"\b(calendar|weekday|holiday|seasonality)\b", re.I), "instrument", "calendar", "calendar", "generic"),
    (re.compile(r"\b(gravity|lagged|prior\s*state|exogenous\s*constraint)\b", re.I), "instrument", "physics_z", "physics_instrument", "vision"),
    (re.compile(r"\b(randomi[sz]ation|lottery|eligibility|encouragement)\b", re.I), "instrument", "rand", "randomization", "policy"),
    (re.compile(r"\b(distance|rainfall|weather)\b", re.I), "instrument", "geo", "geo_instrument", "policy"),
    # Treatments X
    (re.compile(r"\b(treatment|treat|intervention|endogenous|exposure)\b", re.I), "treatment", "treatment", "treatment", "generic"),
    (re.compile(r"\b(demand|purchase|adoption|usage)\b", re.I), "treatment", "demand", "demand", "marketing"),
    (re.compile(r"\b(return|residual(?:ized)?\s*return|position)\b", re.I), "treatment", "return", "equity_return", "finance"),
    (re.compile(r"\b(campaign|ad\s*spend|promo(?:tion)?)\b", re.I), "treatment", "campaign", "campaign", "marketing"),
    (re.compile(r"\b(momentum|velocity|mass)\b", re.I), "treatment", "momentum", "momentum", "vision"),
    (re.compile(r"\b(policy|program|reform|law)\b", re.I), "treatment", "policy", "policy", "policy"),
    # Outcomes Y
    (re.compile(r"\b(outcome|target|dependent|y[_-]?var|response)\b", re.I), "outcome", "outcome", "outcome", "generic"),
    (re.compile(r"\b(sales|revenue|conversion|lift|roi)\b", re.I), "outcome", "sales", "sales", "marketing"),
    (re.compile(r"\b(next[- ]?horizon|forward\s*return|pnl|profit)\b", re.I), "outcome", "fwd_return", "forward_return", "finance"),
    (re.compile(r"\b(stability|boundary|affect|emotion|valence)\b", re.I), "outcome", "affect", "affect", "vision"),
    (re.compile(r"\b(employment|wage|health|mortality|crime)\b", re.I), "outcome", "welfare", "welfare", "policy"),
    # Confounders
    (re.compile(r"\b(confounder|covariate|control\s*for|adjust\s*for)\b", re.I), "confounder", "confounder", "confounder", "generic"),
    (re.compile(r"\b(lighting|camera|noise|visual\s*artifact)\b", re.I), "confounder", "visual_u", "visual_confounder", "vision"),
    (re.compile(r"\b(macro|inflation|sentiment)\b", re.I), "confounder", "macro", "macro", "finance"),
]

_INTENSITY = [
    (re.compile(r"\b(slightly|weakly|mildly)\b", re.I), 0.5),
    (re.compile(r"\b(strongly|very|highly|primary)\b", re.I), 1.4),
]


def parse_text_morphemes(text: str, *, domain: str | None = None) -> MorphemeGraphSpec:
    """
    Parse free text into causal morpheme factors and a proposed IV graph skeleton.

    Domain-agnostic phrase rules (finance / vision / marketing / policy / generic).
    Aligns conceptually with NextFrameSeq text_causal: text acts as a guide for Z/X/Y roles.
    """
    text = (text or "").strip()
    intensity = 1.0
    for pat, scale in _INTENSITY:
        if pat.search(text):
            intensity = scale
            break

    factors: dict[str, MorphemeFactor] = {}
    matched: list[str] = []
    for pat, role, fid, label, rule_domain in _ROLE_RULES:
        if domain and rule_domain not in (domain, "generic"):
            # still allow generic always
            if rule_domain != "generic" and domain != rule_domain:
                continue
        m = pat.search(text)
        if not m:
            continue
        matched.append(f"{role}:{fid}")
        if fid not in factors:
            factors[fid] = MorphemeFactor(
                id=fid,
                label=label,
                role=role,
                weight=intensity,
                phrases=[m.group(0)],
                domain=rule_domain,
            )
        else:
            factors[fid].weight = max(factors[fid].weight, intensity)
            factors[fid].phrases.append(m.group(0))
            # Prefer more specific role if previously generic context
            if factors[fid].role == "context":
                factors[fid].role = role

    if not factors and text:
        # Soft fallback: bag-of-role keywords from word order
        factors["treatment"] = MorphemeFactor("treatment", "treatment", "treatment", 0.5, domain="generic")
        factors["outcome"] = MorphemeFactor("outcome", "outcome", "outcome", 0.5, domain="generic")
        factors["instrument"] = MorphemeFactor("instrument", "instrument", "instrument", 0.4, domain="generic")
        matched.append("fallback:default_iv_triple")

    return propose_iv_roles(list(factors.values()), text=text, matched_rules=matched)


def propose_iv_roles(
    factors: list[MorphemeFactor],
    *,
    text: str = "",
    matched_rules: list[str] | None = None,
) -> MorphemeGraphSpec:
    """Assign Z/X/Y from factors and emit skeleton edges."""
    by_role: dict[str, list[MorphemeFactor]] = {}
    for f in factors:
        by_role.setdefault(f.role, []).append(f)

    instruments = by_role.get("instrument", [])
    treatments = by_role.get("treatment", [])
    outcomes = by_role.get("outcome", [])
    confounders = by_role.get("confounder", [])

    # Ensure at least one of each for a runnable IV sketch
    if not instruments:
        instruments = [MorphemeFactor("Z", "instrument", "instrument", 0.3)]
    if not treatments:
        treatments = [MorphemeFactor("X", "treatment", "treatment", 0.3)]
    if not outcomes:
        outcomes = [MorphemeFactor("Y", "outcome", "outcome", 0.3)]

    edges: list[CausalEdge] = []
    for z in instruments:
        for x in treatments:
            edges.append(
                CausalEdge(
                    source=z.id,
                    target=x.id,
                    beta_iv=0.0,
                    instrument=z.id,
                    confidence=0.2 * z.weight,
                    method="proposed_first_stage",
                    meta={"kind": "Z→X"},
                )
            )
    for x in treatments:
        for y in outcomes:
            edges.append(
                CausalEdge(
                    source=x.id,
                    target=y.id,
                    beta_iv=0.0,
                    instrument=instruments[0].id,
                    confidence=0.2 * x.weight,
                    method="proposed_iv_lift",
                    meta={"kind": "X→Y"},
                )
            )

    all_factors = list({f.id: f for f in factors + instruments + treatments + outcomes + confounders}.values())
    reasoning = (
        f"Text morphemes propose IV graph: Z={{{', '.join(i.id for i in instruments)}}} → "
        f"X={{{', '.join(t.id for t in treatments)}}} → Y={{{', '.join(o.id for o in outcomes)}}}."
    )
    if confounders:
        reasoning += f" Confounders noted: {', '.join(c.id for c in confounders)}."

    return MorphemeGraphSpec(
        factors=all_factors,
        edges=edges,
        instrument_ids=[i.id for i in instruments],
        treatment_ids=[t.id for t in treatments],
        outcome_ids=[o.id for o in outcomes],
        confounder_ids=[c.id for c in confounders],
        text=text,
        matched_rules=matched_rules or [],
        reasoning=reasoning,
    )


def column_roles_from_names(columns: list[str]) -> dict[str, str]:
    """Heuristic map of dataframe column names → causal roles."""
    roles: dict[str, str] = {}
    for c in columns:
        cl = c.lower()
        if any(k in cl for k in ("instrument", "_z", "z_", "spy", "vix", "rate", "lag")):
            roles[c] = "instrument"
        elif any(k in cl for k in ("treat", "campaign", "exposure", "endog", "_x", "x_")):
            roles[c] = "treatment"
        elif any(k in cl for k in ("outcome", "sales", "y_", "_y", "return_fwd", "target")):
            roles[c] = "outcome"
        elif any(k in cl for k in ("post", "period", "time", "date", "t_")):
            roles[c] = "time"
        elif any(k in cl for k in ("group", "unit", "id", "treated")):
            roles[c] = "group"
        else:
            roles[c] = "covariate"
    return roles
