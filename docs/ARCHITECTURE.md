# Architecture — CausalIVSuite (`causaliv`)

## Pipeline

```text
raw data
  → auto_cleanse (Kineteq-inspired)
  → auto_eda (causal readiness + role proposal)
  → auto_kpi (tabular KPIs; optional NextFrameSeq vision)
  → hybrid_rotator (intent → IV | DiD | lift | PDE | explore)
  → strict IV path: 2SLS / lift / validate
  → dynamics path: damped integrator / series drift (PDE proxy)
  → automl auto_analyze (strategy rank)
  → insights (findings, actions, caveats)
```

## Modules

| Module | Role |
|--------|------|
| `iv` / `lift` | 2SLS Wald IV, streaming `CausalLiftEstimator` |
| `did` | Classic 2×2 + micro OLS DiD; multi-period stub |
| `validate` | F-stat, placebo, sign, optional bootstrap |
| `morphemes` | Text → Z/X/Y graph sketch |
| `auto_cleanse` | Missingness, outliers, dtypes, dupes, leakage flags |
| `autoeda` | Profile + readiness score + markdown report |
| `auto_kpi` | Tabular KPI catalog; vision via NextFrameSeq if present |
| `hybrid_rotator` | Rule (+ optional llmintent SLM registry) intent routing |
| `dynamics` | PDE/world-model style discrete drift hooks |
| `automl` | `auto_analyze(df, text_hint=…)` |
| `suite` | `ComprehensiveCausalAutoML` orchestrator |
| `suite.begin_causality_search` | Optional hook → sibling `causalsearch` (question → DAG / evidence) |
| `usecases` | finance / marketing / vision / policy recipes |

**Causal Search:** [`../CausalSearch`](../../CausalSearch) — agentic question mining + hierarchical graph infill. CLI: `python -m causaliv.suite search "Does X cause Y?"`.

## Kineteq / LLMIntent inspiration

- **Unified report objects** (`to_dict` / `to_markdown`) like LLMIntent `AnalysisReport`
- **Facade analyze APIs** (`auto_eda`, `auto_analyze`, suite `run`)
- **SLM registry hook** from `llmintent.benchmark.slm_registry` (no weight load required)
- **MCP/toggle product shape** from EmotiveVision Kineteq notes — optional surfaces, not hard deps

No standalone Kineteq AutoCleanse repo was found on Desktop; cleanse ops are mirrored from standard AutoEDA practice (see `docs/SOTA_AUTOML_CAUSAL_SUITE.md`).
