"""
ou_estimator.py - Ornstein-Uhlenbeck parameter estimation from a spread series.

Assumes the spread follows:
    dS_t = theta * (mu - S_t) * dt + sigma * dW_t

Parameters are estimated via the method-of-moments approach using the
lag-1 autocorrelation of the discrete daily series.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OUParams:
    """Estimated Ornstein-Uhlenbeck parameters for a spread series.

    Attributes
    ----------
    mu:
        Long-run equilibrium (sample mean of the spread).
    theta:
        Speed of mean reversion, annualised (units: 1/year).
        Derived from lag-1 autocorrelation: theta = -ln(rho) / dt,  dt = 1/252.
    sigma:
        Diffusion coefficient, matching the continuous-time SDE.
        Derived from steady-state variance: sigma = sqrt(2 * theta * Var(spread)).
    half_life:
        Number of trading days for the spread to cover half the distance to mu.
        half_life = ln(2) / theta * 252.
    ou_std:
        Steady-state standard deviation: sigma / sqrt(2 * theta).
        Equals the expected long-run spread dispersion.
    """

    mu: float
    theta: float
    sigma: float
    half_life: float
    ou_std: float


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of sanity-checking OUParams for tradability.

    Attributes
    ----------
    is_valid:
        True only when all checks pass.
    reason:
        Human-readable explanation of the first failing check, or
        "All checks passed." on success.
    """

    is_valid: bool
    reason: str


# ---------------------------------------------------------------------------
# Estimation
# ---------------------------------------------------------------------------

_TRADING_DAYS = 252
_DT = 1.0 / _TRADING_DAYS


def estimate_ou(spread: pd.Series) -> OUParams:
    """Estimate OU parameters from a spread series via method-of-moments.

    The lag-1 autocorrelation of the discrete daily series is used as a
    sufficient statistic for theta.  The variance is assumed to have reached
    its steady-state value (appropriate for cointegrated pairs).

    Parameters
    ----------
    spread:
        Daily spread series (e.g. INFY - beta * WIT - alpha).
        NaNs are dropped before estimation.

    Returns
    -------
    OUParams

    Raises
    ------
    ValueError
        If the spread has fewer than 30 observations after dropping NaNs, or
        if the lag-1 autocorrelation is non-positive (implying no mean reversion).
    """
    clean = spread.dropna()

    if len(clean) < 30:
        raise ValueError(
            f"Spread has only {len(clean)} non-NaN observations; need at least 30."
        )

    mu = float(clean.mean())
    var = float(clean.var(ddof=1))

    # Lag-1 autocorrelation via pandas (handles alignment automatically)
    rho = float(clean.autocorr(lag=1))

    if rho <= 0:
        raise ValueError(
            f"Lag-1 autocorrelation is {rho:.4f}; must be positive for mean-reverting spread."
        )

    theta = -math.log(rho) / _DT                  # annualised mean-reversion speed
    sigma = math.sqrt(2.0 * theta * var)           # diffusion coefficient
    half_life = (math.log(2.0) / theta) * _TRADING_DAYS   # in trading days
    ou_std = sigma / math.sqrt(2.0 * theta)        # steady-state std

    return OUParams(
        mu=mu,
        theta=theta,
        sigma=sigma,
        half_life=half_life,
        ou_std=ou_std,
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

_MIN_HALF_LIFE_DAYS = 3.0
_MAX_HALF_LIFE_DAYS = 60.0


def validate_ou_params(
    params: OUParams,
    min_half_life: float = _MIN_HALF_LIFE_DAYS,
    max_half_life: float = _MAX_HALF_LIFE_DAYS,
) -> ValidationResult:
    """Check whether estimated OU parameters are suitable for a trading strategy.

    Checks (evaluated in order, first failure returned):
    1. theta > 0  - spread must be mean-reverting
    2. sigma > 0  - diffusion must be positive
    3. min_half_life <= half_life <= max_half_life
       - too short => over-trading / noise
       - too long  => capital tied up for months with no resolution

    Parameters
    ----------
    params:
        Output of `estimate_ou`.
    min_half_life:
        Lower bound on half-life in trading days (default 3).
    max_half_life:
        Upper bound on half-life in trading days (default 60).

    Returns
    -------
    ValidationResult
    """
    if params.theta <= 0:
        return ValidationResult(
            is_valid=False,
            reason=f"theta = {params.theta:.4f}: non-positive, spread is not mean-reverting.",
        )

    if params.sigma <= 0:
        return ValidationResult(
            is_valid=False,
            reason=f"sigma = {params.sigma:.4f}: non-positive diffusion coefficient.",
        )

    if params.half_life < min_half_life:
        return ValidationResult(
            is_valid=False,
            reason=(
                f"half_life = {params.half_life:.1f} days is below the minimum "
                f"of {min_half_life:.0f} days; spread reverts too quickly "
                f"(likely noise, not true cointegration)."
            ),
        )

    if params.half_life > max_half_life:
        return ValidationResult(
            is_valid=False,
            reason=(
                f"half_life = {params.half_life:.1f} days exceeds the maximum "
                f"of {max_half_life:.0f} days; mean reversion is too slow "
                f"to support a short-horizon trading strategy."
            ),
        )

    return ValidationResult(is_valid=True, reason="All checks passed.")


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from statarb.data_loader import load_pair
    from statarb.spread_engine import run_ols

    print("Loading INFY / WIT (2y daily) ...")
    y, x = load_pair("INFY", "WIT", lookback_years=2)
    print(f"  {len(y)} trading days  |  {y.index[0].date()} to {y.index[-1].date()}")

    ols = run_ols(y, x)
    print(f"\nSpread constructed  (beta={ols.beta:.4f}, alpha={ols.alpha:.4f})")

    params = estimate_ou(ols.spread)
    validation = validate_ou_params(params)

    SEP = "-" * 52
    print(f"\nOU Parameters\n{SEP}")
    print(f"  mu (equilibrium)   : {params.mu:+.6f}")
    print(f"  theta (annualised) : {params.theta:.4f}  (1/yr)")
    print(f"  sigma              : {params.sigma:.6f}")
    print(f"  half_life          : {params.half_life:.2f} trading days")
    print(f"  ou_std             : {params.ou_std:.6f}")

    print(f"\nValidation\n{SEP}")
    status = "PASS" if validation.is_valid else "FAIL"
    print(f"  Status : {status}")
    print(f"  Reason : {validation.reason}")
