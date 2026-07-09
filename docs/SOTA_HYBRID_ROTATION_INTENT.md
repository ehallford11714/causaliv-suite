# SOTA — Hybrid rotation & intent → IV vs PDE

## Problem

Given a user/use-case **intent** (text or recipe), route an AutoML causal suite to the correct **estimand family**:

| Intent | Branch | Estimand |
|--------|--------|----------|
| `iv_identify` | **strict IV** | Wald / 2SLS β_IV (LATE under monotonicity) |
| `treatment_lift` | lift (IV) | Causal lift under instrument |
| `panel_did` | DiD | ATT under parallel trends |
| `dynamics_pde` | **PDE / world-model** | Temporal evolution, drift, forecast path |
| `kpi_explore` | explore | AutoEDA + KPI mining only |

**Strictness rule:** identification intents must not silently fall back to correlational OLS or unconstrained ML. Dynamics intents must not label drift norms as ATT/β_IV.

## SOTA landscape (routing & hybrid models)

| Line | Idea | Relevance |
|------|------|-----------|
| **Mixture-of-Experts / routers** | Learned gate over specialist models | Intent→method is a discrete MoE over estimands |
| **LLM tool routers** | SLM/LLM classifies query → tool | Hybrid rotator; optional SLM annotation |
| **AutoML portfolio selection** | Meta-learn algorithm choice | Causal constraints shrink the portfolio |
| **World models** (Dreamer, V-JEPA, PHANTOM) | Latent dynamics for prediction | PDE branch ≈ discrete dynamics, not IV |
| **Deep IV / Dual IV** | Neural IV | Roadmap for nonlinear first stages |
| **Double / Orthogonal ML** | Nuisance ML + orthogonal score | Roadmap for high-dim W with IV/DiD |

### SLM hybrid rotation (this repo)

**Search result:** no `HybridRotator` package on Desktop/research. Closest artifacts:

- `llmintent.benchmark.slm_registry` — gpt2 / distilgpt2 / opt-125m registry
- LLMIntent live intent pipeline (`analyze_prompt`, `IntentTrace`)
- NextFrameSeq **motion drift** / physics heuristics as PDE-like dynamics

**Implemented:** `causaliv.hybrid_rotator.HybridRotator`

1. **Rule backend (default):** phrase + use-case priors → `CausalIntent` → branch flags  
2. **Optional SLM backend:** if `llmintent` installed and `prefer_slm=True`, annotate decision with registry metadata (weights not required for v0.1)

### Intent → IV vs PDE rules (v0.1)

```text
if scores(IV) and scores(PDE) nearly tied → hybrid (run both; label separately)
elif IV / lift / identify phrases     → strict_iv=True, run 2SLS+validate
elif DiD / panel / pre-post           → run DiD
elif PDE / dynamics / world-model /
     drift / next-frame / physics     → run_pde dynamics hooks (no causal ATT claim)
elif kpi / eda / explore              → KPI+EDA only
else                                  → hybrid soft default via AutoEDA strategy policy
```

## Gaps vs full SOTA

- No learned router (logistic/MoE) over labeled intents yet
- No HF generation / zero-shot NLI classifier wired by default
- PDE branch is a **damped integrator / series drift proxy**, not a continuum PDE or NPE solver
- Deep IV, Cross-fitting DML-IV, weak-IV robust CIs on roadmap

See also: `SOTA_AUTOML_CAUSAL_SUITE.md`, `SOTA_IV_CAUSAL_ANALYSIS.md`.
