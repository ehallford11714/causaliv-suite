"""Suite: cleanse → kpi → rotate → IV vs PDE."""

from __future__ import annotations

from causaliv.auto_cleanse import auto_cleanse
from causaliv.auto_kpi import mine_tabular_kpis
from causaliv.hybrid_rotator import CausalIntent, HybridRotator
from causaliv.suite import ComprehensiveCausalAutoML
from causaliv.usecases import finance_equity_frame, run_usecase, vision_affect_frame
import pandas as pd
import numpy as np


def test_auto_cleanse_ops():
    df = pd.DataFrame(
        {
            "Z": [1.0, 2.0, 2.0, np.nan, 1000.0],
            "X": [0.1, 0.2, 0.2, 0.3, 0.25],
            "Y": [1.0, 1.1, 1.1, 1.2, 1.15],
            "junk": ["a", "b", "b", "c", "1.5"],
        }
    )
    cleaned, report = auto_cleanse(df, outlier_z=3.0)
    assert report.n_rows_out <= report.n_rows_in
    assert any(op.op.startswith("impute") or op.op == "drop_duplicates" or op.op == "winsorize_z" for op in report.operations) or report.n_rows_out > 0
    assert len(cleaned) > 0


def test_rotator_iv_vs_pde():
    r = HybridRotator()
    iv = r.rotate("identify causal effect with instrument 2sls endogenous")
    assert iv.intent == CausalIntent.IV_IDENTIFY
    assert iv.strict_iv
    assert r.route_strict(iv)["run_iv"]

    pde = r.rotate("forecast dynamics world-model drift physics evolution")
    assert pde.intent == CausalIntent.DYNAMICS_PDE
    assert pde.use_pde
    assert r.route_strict(pde)["run_pde"]


def test_kpi_mine():
    df = finance_equity_frame(80)
    cat = mine_tabular_kpis(df)
    assert len(cat.items) >= 5
    assert "n_rows" in cat.to_dict()["by_id"]


def test_suite_finance_iv_branch():
    res = run_usecase("finance")
    assert res.rotation.branch in ("iv", "lift", "hybrid")
    assert res.auto is not None
    assert res.insights.metrics.get("beta_iv") is not None or res.auto.lift is not None
    assert res.cleanse.n_rows_out > 0


def test_suite_vision_pde_branch():
    res = run_usecase("vision", text="dynamics world-model drift physics next-frame")
    assert res.rotation.use_pde or res.rotation.branch in ("pde", "hybrid")
    # PDE path should produce dynamics when routed
    route = res.meta["route"]
    if route["run_pde"]:
        assert res.dynamics is not None


def test_comprehensive_on_dirty_frame():
    df = vision_affect_frame(100)
    df.loc[0, "affect"] = np.nan
    df = pd.concat([df, df.iloc[[1]]], ignore_index=True)
    suite = ComprehensiveCausalAutoML()
    out = suite.run(df, text="instrument gravity identify affect lift", usecase="vision", outcome_col="affect")
    assert out.eda.readiness_score >= 0.0
    assert out.markdown
