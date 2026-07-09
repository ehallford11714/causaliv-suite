# SOTA — IV & causal analysis (map to `causaliv`)

## Instrumental variables

| Method | Status in causaliv |
|--------|-------------------|
| Wald / just-ID 2SLS β = Cov(Z,Y)/Cov(Z,X) | **Implemented** (`estimate_2sls`, `estimate_iv_lift`) |
| First-stage F, weak-IV flag | **Implemented** |
| LIML / Fuller | Roadmap |
| Many instruments / jackknife IV | Roadmap |
| Deep IV / Dual IV | Roadmap |
| Double ML + IV | Roadmap |
| OverID (Sargan/Hansen) | Stub warning only |

### Classic references

- Angrist & Pischke, *Mostly Harmless Econometrics*
- Stock & Yogo weak-instrument thresholds
- Hartford et al., Deep IV (2017)
- Chernozhukov et al., Double/Debiased ML

## Causal lift / uplift

| Method | Status |
|--------|--------|
| IV lift as LATE proxy | **Implemented** |
| Meta-learners (T/X/R) for uplift | Roadmap |
| Uplift random forests | Roadmap |

## DiD / synthetic control / event study

| Method | Status |
|--------|--------|
| Classic 2×2 + OLS micro DiD | **Implemented** |
| Multi-period collapse stub | **Implemented** |
| Event-study leads/lags | Roadmap |
| Synthetic control / SDID | Brief mention only — roadmap |

**Parallel trends:** documented on `DiDResult.parallel_trends_note`.

## Validation

| Check | Status |
|-------|--------|
| First-stage F | Yes |
| Placebo / permutation Z | Yes |
| Sign stability | Yes |
| Bootstrap CI | Optional |
| Cinelli–Hazlett sensitivity | Roadmap (docs only) |
| Pre-trends | Via DiD design notes |

## Textual / LLM-guided graphs

`parse_text_morphemes` — phrase rules → Z/X/Y (domain-agnostic). Aligns with NextFrameSeq `text_causal` conceptually. LLM graph proposal = roadmap (`[slm]` extra).

## AutoEDA / AutoML

See `SOTA_AUTOML_CAUSAL_SUITE.md`. Implemented: readiness score, role proposal, `auto_analyze`, comprehensive suite.

## Citations (starting set)

1. Angrist, J. & Pischke, J. (2009). *Mostly Harmless Econometrics*.  
2. Stock, J. & Yogo, M. (2005). Testing for weak instruments.  
3. Imbens, G. & Angrist, J. (1994). Identification and LATE.  
4. Hartford, J. et al. (2017). Deep IV.  
5. Chernozhukov, V. et al. (2018). Double/Debiased ML.  
6. Callaway, B. & Sant’Anna, P. (2021). Difference-in-differences with multiple periods.  
7. Cinelli, C. & Hazlett, C. (2020). Making sense of sensitivity.  
8. Athey, S. & Imbens, G. (2016). Recursive partitioning for heterogeneous causal effects (uplift lineage).
