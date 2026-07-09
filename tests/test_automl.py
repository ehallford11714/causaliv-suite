"""AutoEDA / AutoML tests."""

from __future__ import annotations

from causaliv.adapters import synthetic_iv_dgp
from causaliv.autoeda import auto_eda
from causaliv.automl import auto_analyze
from causaliv.loop import AutoCausalLoop


def test_auto_eda_roles():
    df = synthetic_iv_dgp(100)
    eda = auto_eda(df, text_hint="instrument Z treatment X outcome Y")
    assert eda.readiness_score > 0.3
    assert eda.roles.outcome is not None
    assert eda.to_markdown()


def test_auto_analyze():
    df = synthetic_iv_dgp(150)
    res = auto_analyze(df, text_hint="identify iv lift")
    assert res.recommended in ("iv", "iv+did", "did", "none")
    assert res.lift is not None
    assert res.markdown


def test_auto_loop():
    df = synthetic_iv_dgp(120)
    report = AutoCausalLoop().run_frame(df, z_col="Z", x_col="X", y_col="Y", text="instrument treatment outcome")
    assert report.lift is not None
    assert report.validation is not None
