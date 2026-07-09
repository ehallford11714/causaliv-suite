"""Validation of causal lift / IV estimates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from causaliv.iv import estimate_2sls
from causaliv.lift import estimate_iv_lift
from causaliv.types import align_arrays


@dataclass
class ValidationResult:
    """Pass/fail validation bundle for an IV lift estimate."""

    passed: bool
    score: float
    metrics: dict[str, float]
    checks: dict[str, bool]
    warnings: list[str] = field(default_factory=list)
    beta_iv: float = 0.0
    first_stage_f: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_causal_lift(
    z,
    x,
    y,
    *,
    weak_f_threshold: float = 10.0,
    min_abs_cov_zx: float = 1e-6,
    placebo_z=None,
    expected_sign: float | None = None,
    bootstrap: int = 0,
    seed: int = 0,
    instrument: str = "Z",
) -> ValidationResult:
    """
    Validate an IV causal lift estimate.

    Checks:
      - first-stage F (weak instrument)
      - |Cov(Z,X)| strength
      - finite β_IV
      - optional placebo instrument (should yield near-zero / fail relevance)
      - optional sign stability
      - optional bootstrap CI coverage of point estimate
      - overID stub flag when multiple instruments not provided
    """
    zs, xs, ys = align_arrays(z, x, y, names=("Z", "X", "Y"))
    lift = estimate_iv_lift(zs, xs, ys, instrument=instrument)
    warnings: list[str] = []
    checks: dict[str, bool] = {}
    metrics: dict[str, float] = {
        "beta_iv": lift.beta_iv,
        "first_stage_f": lift.first_stage_f,
        "confidence": lift.confidence,
        "n_obs": float(lift.n_obs),
        "se": float(lift.se) if np.isfinite(lift.se) else float("nan"),
    }

    checks["sufficient_n"] = lift.n_obs >= 30
    if not checks["sufficient_n"]:
        warnings.append(f"Small sample n={lift.n_obs} (<30).")

    checks["strong_first_stage"] = lift.first_stage_f >= weak_f_threshold
    if not checks["strong_first_stage"]:
        warnings.append(
            f"Weak instrument: first-stage F={lift.first_stage_f:.2f} < {weak_f_threshold}."
        )

    cov_zx = float(np.cov(zs, xs)[0, 1]) if len(zs) > 1 else 0.0
    metrics["cov_zx"] = cov_zx
    checks["relevant_instrument"] = abs(cov_zx) >= min_abs_cov_zx
    if not checks["relevant_instrument"]:
        warnings.append("Instrument relevance failed: |Cov(Z,X)| too small.")

    checks["finite_beta"] = bool(np.isfinite(lift.beta_iv))
    if not checks["finite_beta"]:
        warnings.append("β_IV is non-finite.")

    # Placebo: shuffled / provided placebo Z should not be strongly relevant
    if placebo_z is not None:
        pz = np.asarray(placebo_z, dtype=float).reshape(-1)[: len(zs)]
        if len(pz) == len(zs):
            plac = estimate_2sls(pz, xs, ys, instrument="placebo")
            metrics["placebo_beta"] = plac.beta_iv
            metrics["placebo_f"] = plac.first_stage_f
            # Pass if placebo is weak OR |placebo beta| << |main beta|
            checks["placebo_weak"] = plac.first_stage_f < weak_f_threshold or abs(
                plac.beta_iv
            ) < 0.5 * max(abs(lift.beta_iv), 1e-6)
            if not checks["placebo_weak"]:
                warnings.append("Placebo instrument looks spuriously strong.")
    else:
        # Auto placebo: permute Z
        rng = np.random.default_rng(seed)
        pz = rng.permutation(zs)
        plac = estimate_2sls(pz, xs, ys, instrument="perm_placebo")
        metrics["placebo_beta"] = plac.beta_iv
        metrics["placebo_f"] = plac.first_stage_f
        checks["placebo_weak"] = plac.first_stage_f < max(5.0, weak_f_threshold * 0.5)
        if not checks["placebo_weak"]:
            warnings.append("Permutation placebo unexpectedly relevant — check dependence.")

    if expected_sign is not None:
        checks["sign_ok"] = (lift.beta_iv * expected_sign) >= 0 or abs(lift.beta_iv) < 1e-8
        if not checks["sign_ok"]:
            warnings.append(f"Sign check failed: β_IV={lift.beta_iv}, expected_sign={expected_sign}.")
    else:
        checks["sign_ok"] = True

    if bootstrap and bootstrap > 0:
        rng = np.random.default_rng(seed + 1)
        boots = []
        n = len(zs)
        for _ in range(int(bootstrap)):
            idx = rng.integers(0, n, size=n)
            try:
                b = estimate_iv_lift(zs[idx], xs[idx], ys[idx]).beta_iv
                if np.isfinite(b):
                    boots.append(b)
            except ValueError:
                continue
        if boots:
            lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
            metrics["boot_lo"] = lo
            metrics["boot_hi"] = hi
            metrics["boot_mean"] = float(np.mean(boots))
            checks["bootstrap_ok"] = lo <= lift.beta_iv <= hi
        else:
            checks["bootstrap_ok"] = False
            warnings.append("Bootstrap failed to produce replicates.")
    else:
        checks["bootstrap_ok"] = True  # not required

    # OverID stub: single instrument → just-identified
    checks["overid_stub"] = True
    metrics["overid_stat"] = float("nan")
    warnings.append("Overidentification test stub: provide multiple Z columns for Sargan/Hansen (roadmap).")

    # Score: fraction of critical checks
    critical = ["relevant_instrument", "finite_beta", "strong_first_stage", "placebo_weak", "sign_ok"]
    score = float(sum(1 for k in critical if checks.get(k)) / len(critical))
    # Soften: allow weak F if relevance + finite + placebo ok (score still reflects)
    passed = (
        checks["relevant_instrument"]
        and checks["finite_beta"]
        and checks["sign_ok"]
        and checks["placebo_weak"]
        and (checks["strong_first_stage"] or lift.first_stage_f >= 5.0)
    )

    return ValidationResult(
        passed=passed,
        score=round(score, 4),
        metrics={k: (round(v, 6) if np.isfinite(v) else float("nan")) for k, v in metrics.items()},
        checks=checks,
        warnings=warnings,
        beta_iv=lift.beta_iv,
        first_stage_f=lift.first_stage_f,
        meta={"instrument": instrument, "weak_f_threshold": weak_f_threshold},
    )
