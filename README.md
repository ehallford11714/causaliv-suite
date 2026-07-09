![Logo](assets/logo.svg)

# CausalIVSuite (`causaliv`)

Domain-agnostic **instrumental variables**, **causal lift**, **DiD**, validation, textual morphemes, plus a full AutoML / auto-causal pipeline: AutoCleanse → AutoEDA → AutoKPI → hybrid intent rotator (strict IV vs PDE) → fit → Insights.

## Features

- Classic IV / 2SLS-style lift estimation and DiD helpers
- Synthetic DGPs and ready-made use cases (finance, vision, policy, …)
- AutoCleanse / AutoEDA / AutoKPI scaffolding
- SLM hybrid rotator: intent → strict IV vs PDE path
- CLI suite runner and Python API

## Install

```bash
cd research/CausalIVSuite
pip install -e .
pip install -e ".[dev]"
# optional
pip install -e ".[slm]"      # llmintent SLM registry annotation
pip install -e ".[automl]"   # reserved for future sklearn backends
```

## Quick start

```python
from causaliv import estimate_iv_lift, auto_analyze
from causaliv.adapters import synthetic_iv_dgp
from causaliv.usecases import run_usecase

df = synthetic_iv_dgp(200)
print(estimate_iv_lift(df.Z, df.X, df.Y).beta_iv)
print(auto_analyze(df, text_hint="identify iv").recommended)

result = run_usecase("finance")
print(result.rotation.intent, result.insights.headline)
```

### CLI

```bash
python -m causaliv.suite run --usecase finance --text "instrument SPY identify lift"
python -m causaliv.suite run --usecase vision --text "dynamics world-model drift"
python -m causaliv.suite info
python -m causaliv demo policy
```

## Docs

- [ARCHITECTURE.md](docs/ARCHITECTURE.md)
- [SOTA_IV_CAUSAL_ANALYSIS.md](docs/SOTA_IV_CAUSAL_ANALYSIS.md)
- [SOTA_HYBRID_ROTATION_INTENT.md](docs/SOTA_HYBRID_ROTATION_INTENT.md)
- [SOTA_AUTOML_CAUSAL_SUITE.md](docs/SOTA_AUTOML_CAUSAL_SUITE.md)

## Related suite

| Project | Role |
|---------|------|
| [NextFrameSeq](https://github.com/ehallford11714/nextframeseq) | Vision / next-frame prediction & demos |
| [CausalSearch](https://github.com/ehallford11714/causal-search) | Causal evidence search & DAG infill |
| [CausalBridge](https://github.com/ehallford11714/causal-bridge) | Control plane for the product suite |

## License

MIT
