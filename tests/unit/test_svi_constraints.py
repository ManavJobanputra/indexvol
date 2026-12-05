"""Constrained SVI (F3, F6). All smiles here are SYNTHETIC."""

import numpy as np
import pytest

from indexvol import config
from indexvol.svi import SVIParams, fit_svi, gatheral_g


def _p(a, b, rho, m, s):
    return SVIParams(a=a, b=b, rho=rho, m=m, s=s, converged=True, n_points=0)


def _iv(p, k, T):
    return np.sqrt(p.total_variance(k) / T)


def test_constrained_fit_enforces_lee_bound():
    truth = _p(0.01, 1.5, -0.9, 0.0, 0.05)  # wing slope b(1+|rho|) = 2.85 > 2
    k, T = np.linspace(-1.0, 1.0, 41), 0.1  # wide enough for the wings to dominate
    raw = fit_svi(k, _iv(truth, k, T), T, constrained=False)
    assert raw.b * (1 + abs(raw.rho)) > 2.0  # the unconstrained fit follows the data
    fit = fit_svi(k, _iv(truth, k, T), T)
    assert fit.converged
    assert fit.b * (1 + abs(fit.rho)) <= 2.0 + 1e-9


def test_fit_on_a_bound_is_flagged():
    truth = _p(0.01, 6.0, -0.6, 0.0, 0.05)  # wants b = 6, raw SVI caps b at 5
    k, T = np.linspace(-1.0, 1.0, 41), 0.1
    raw = fit_svi(k, _iv(truth, k, T), T, constrained=False)
    assert "b" in raw.on_bound


def test_constrained_fit_removes_butterfly_arbitrage():
    truth = _p(0.001, 0.15, -0.99, 0.02, 0.02)
    k, T = np.linspace(-0.3, 0.3, 41), 0.05
    assert gatheral_g(truth, k).min() < -0.1  # the target itself is arbitrageable
    fit = fit_svi(k, _iv(truth, k, T), T)
    assert fit.converged
    assert gatheral_g(fit, np.linspace(k.min(), k.max(), 201)).min() >= -1e-6


def test_constrained_fit_respects_calendar_floor():
    k = np.linspace(-0.2, 0.2, 31)
    short = _p(0.004, 0.10, -0.5, 0.0, 0.05)
    long_truth = _p(0.006, 0.05, 0.3, 0.0, 0.05)  # dips below the short slice on the left
    assert np.any(long_truth.total_variance(k) < short.total_variance(k))
    fit = fit_svi(k, _iv(long_truth, k, 0.2), 0.2, calendar_floor=(short, k.min(), k.max()))
    grid = np.linspace(k.min(), k.max(), 201)
    assert np.all(fit.total_variance(grid) >= short.total_variance(grid) - 1e-7)


def test_minimum_variance_non_negative():
    truth = _p(0.002, 0.3, -0.5, 0.0, 0.1)
    k, T = np.linspace(-0.3, 0.3, 30), 0.1
    fit = fit_svi(k, _iv(truth, k, T), T)
    assert fit.a + fit.b * fit.s * np.sqrt(1 - fit.rho ** 2) >= 0.0


def test_too_few_points_is_not_fitted():
    n = config.MIN_STRIKES_FOR_SVI - 1
    k = np.linspace(-0.1, 0.1, n)
    fit = fit_svi(k, np.full(n, 0.15), 0.1)
    assert not fit.converged
    assert fit.status == "too_few_points"
    assert fit.n_points == n


@pytest.mark.parametrize("weighting", ["vega", "none", "iv"])
def test_clean_smile_recovered_by_constrained_fit(weighting):
    truth = _p(0.01, 0.10, -0.4, -0.05, 0.10)
    k, T = np.linspace(-0.3, 0.3, 60), 0.1
    fit = fit_svi(k, _iv(truth, k, T), T, vega=np.linspace(0.2, 1.0, 60), weighting=weighting)
    assert fit.converged and fit.on_bound == ()
    assert np.allclose(fit.total_variance(k), truth.total_variance(k), atol=2e-5)


@pytest.mark.parametrize("constrained", [True, False])
def test_fit_is_deterministic(constrained):
    truth = _p(0.01, 0.10, -0.4, -0.05, 0.10)
    k, T = np.linspace(-0.3, 0.3, 25), 0.1
    iv = _iv(truth, k, T) * (1 + 0.01 * np.sin(np.arange(25)))
    a = fit_svi(k, iv, T, constrained=constrained)
    b = fit_svi(k, iv, T, constrained=constrained)
    assert (a.a, a.b, a.rho, a.m, a.s) == (b.a, b.b, b.rho, b.m, b.s)


def test_unknown_weighting_rejected():
    k = np.linspace(-0.1, 0.1, 20)
    with pytest.raises(ValueError):
        fit_svi(k, np.full(20, 0.15), 0.1, weighting="price")


def test_calendar_floor_against_several_earlier_expiries():
    k = np.linspace(-0.2, 0.2, 31)
    first = _p(0.004, 0.20, 0.0, 0.0, 0.05)    # steep wings, observed on the full range
    second = _p(0.006, 0.02, 0.0, 0.0, 0.05)   # observed only near the money
    truth = _p(0.007, 0.03, 0.0, 0.0, 0.05)    # below `first` in the wings
    assert np.any(truth.total_variance(k) < first.total_variance(k))
    floors = [(first, -0.2, 0.2), (second, -0.05, 0.05)]
    fit = fit_svi(k, _iv(truth, k, 0.3), 0.3, calendar_floor=floors)
    grid = np.linspace(-0.2, 0.2, 201)
    assert np.all(fit.total_variance(grid) >= first.total_variance(grid) - 1e-7)
