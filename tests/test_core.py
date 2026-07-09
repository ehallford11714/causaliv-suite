"""Core IV / DiD / validate / morpheme tests (synthetic, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causaliv import (
    difference_in_differences,
    estimate_iv_lift,
    parse_text_morphemes,
    validate_causal_lift,
)
from causaliv.adapters import synthetic_iv_dgp


def test_iv_lift_recovers_beta():
    df = synthetic_iv_dgp(400, beta=1.5, pi=0.9, seed=1)
    lift = estimate_iv_lift(df["Z"], df["X"], df["Y"])
    assert abs(lift.beta_iv - 1.5) < 0.35
    assert lift.first_stage_f > 10


def test_validate_pass():
    df = synthetic_iv_dgp(300, seed=2)
    val = validate_causal_lift(df["Z"], df["X"], df["Y"], bootstrap=20)
    assert "first_stage_f" in val.metrics
    assert val.checks["finite_beta"]


def test_did_2x2():
    res = difference_in_differences(
        {"pre_treated": 2.0, "pre_control": 1.0, "post_treated": 5.0, "post_control": 2.0}
    )
    assert abs(res.att - 2.0) < 1e-9


def test_did_micro():
    rng = np.random.default_rng(0)
    n = 200
    treated = rng.binomial(1, 0.5, n)
    post = rng.binomial(1, 0.5, n)
    y = 1.0 + 0.5 * treated + 0.5 * post + 1.5 * treated * post + rng.normal(size=n)
    res = difference_in_differences(y=y, treated=treated, post=post)
    assert abs(res.att - 1.5) < 0.5


def test_morphemes_iv_roles():
    g = parse_text_morphemes("interest rate instrument affects demand treatment then sales outcome")
    assert g.instrument_ids
    assert g.treatment_ids
    assert g.outcome_ids
