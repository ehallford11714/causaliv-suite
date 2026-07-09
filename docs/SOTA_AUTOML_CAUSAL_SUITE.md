# SOTA — AutoML / auto-causal suite architecture

## Product shape (Kineteq / LLMIntent inspired)

End-to-end **report-first** workflow:

1. **Cleanse** → mutation log  
2. **EDA** → readiness + role proposal  
3. **KPI mine** → morpheme-like feature catalog  
4. **Rotate intent** → IV vs PDE vs DiD  
5. **Fit under constraints** → ranked strategies  
6. **Insights** → findings, actions, caveats (markdown + JSON)

This mirrors LLMIntent’s `AnalysisReport` facade and EmotiveVision’s Kineteq-style optional surfaces (graceful fallback when SLM/MCP absent).

## End-to-end diagram

```text
┌────────────┐   ┌─────────────┐   ┌──────────┐   ┌────────────────┐
│ raw table  │→  │ AutoCleanse │→  │ AutoEDA  │→  │ Auto KPI mine  │
└────────────┘   └─────────────┘   └──────────┘   └───────┬────────┘
                                                          ▼
                                              ┌───────────────────────┐
                                              │ SLM Hybrid Rotator    │
                                              │ intent → branch flags │
                                              └───────────┬───────────┘
                     ┌────────────────────────────────────┼────────────────────────┐
                     ▼                                    ▼                        ▼
              strict IV / lift                      DiD / panel              PDE dynamics
              validate_causal_lift                  ATT + notes              drift rollout
                     └────────────────────────────────────┬────────────────────────┘
                                                          ▼
                                              ┌───────────────────────┐
                                              │ InsightReport + MD/JSON│
                                              └───────────────────────┘
```

## Kineteq auto-cleanse — review notes

**Finding:** No `kineteq` / `autoeda` / `autocleanse` source tree was located under Desktop/research (EmotiveVision references `kineteq-mcp-app` as an external MCP bus; LLMIntent cites SemanticExtractionLLms as Kineteq lineage for *morphemes*, not data cleanse).

**Mirrored operations in `causaliv.auto_cleanse`:**

| Op | Behavior |
|----|----------|
| `coerce_numeric` / `coerce_datetime` | Object → numeric/datetime when majority parses |
| `drop_high_missing` | Drop cols with missing ≥ threshold |
| `drop_constant` | Drop ≤1 unique |
| `drop_duplicates` | Exact row dedupe |
| `impute_median` / `impute_mode` | Fill remaining NA |
| `winsorize_z` | Clip |z| > k |
| `leakage_flag` | Warn on |corr(col,Y)| ≥ τ (no silent drop) |
| `timezone_normalize` + `sort_time` | UTC + panel order |

## KPI mining integration

| Source | Integration |
|--------|-------------|
| NextFrameSeq `KPIMiner` | `mine_vision_kpis()` imports when installed |
| Tabular | `mine_tabular_kpis()` always (mean/std/cv/acf1/corr) |
| Finance KPIs | Use-case frames + NextFrameSeq finance domain separately |

## AutoML causal policy

`auto_analyze` ranks `iv` / `did` / `iv+did` / `none` using EDA roles + validation score. Suite may **override** via rotator (e.g. force PDE).

## CLI

```bash
pip install -e .
python -m causaliv.suite run --usecase finance --text "instrument SPY identify lift"
python -m causaliv.suite run --usecase vision --text "dynamics world-model drift"
python -m causaliv demo generic_iv
```

## Gaps vs full SOTA AutoML

- No hyperparameter search over first-stage models (Ridge/RF/DeepIV)
- No cross-fit DML; no synthetic control / SDID
- No LLM narrative insights (template insights only)
- Cleanse is heuristic, not learned quality models
