"""Tests for SVI fitting, surface interpolation and arbitrage checks (SYNTHETIC data)."""

import numpy as np
import pytest

from indexvol.arbitrage import butterfly_violations, calendar_violations
from indexvol.surface import ExpiryFit, Surface
from indexvol.svi import SVIParams, fit_svi, gatheral_g


def _true_svi_params():
    return SVIParams(a=0.01, b=0.10, rho=-0.4, m=-0.05, s=0.10, converged=True, n_points=50)


def test_svi_recovers_synthetic_smile():
    p = _true_svi_params()
    T = 0.1
    k = np.linspace(-0.3, 0.3, 60)
    w = p.total_variance(k)
    iv = np.sqrt(w / T)
    fit = fit_svi(k, iv, T, n_starts=8, seed=1)
    assert fit.converged
    # compare fit total variance to truth
    assert np.allclose(fit.total_variance(k), w, atol=2e-4)


def test_svi_too_few_points_returns_not_converged():
    fit = fit_svi(np.array([0.0, 0.1]), np.array([0.2, 0.21]), 0.1)
    assert not fit.converged


def test_svi_constraints_hold():
    p = _true_svi_params()
    T = 0.2
    k = np.linspace(-0.4, 0.4, 40)
    iv = np.sqrt(p.total_variance(k) / T)
    fit = fit_svi(k, iv, T, n_starts=6, seed=3)
    assert fit.b >= 0
    assert abs(fit.rho) < 1
    assert fit.s > 0
    assert fit.a + fit.b * fit.s * np.sqrt(1 - fit.rho ** 2) >= -1e-9


def test_gatheral_g_nonnegative_for_flat_smile():
    params = SVIParams(a=0.02, b=0.0, rho=0.0, m=0.0, s=0.1, converged=True, n_points=10)
    k = np.linspace(-0.2, 0.2, 50)
    g = gatheral_g(params, k)
    assert np.all(g >= -1e-8)


def test_surface_no_extrapolation_in_T():
    p = _true_svi_params()
    fits = []
    for T in (0.1, 0.2):
        k = np.linspace(-0.3, 0.3, 20)
        iv = np.sqrt(p.total_variance(k) / T)
        fits.append(ExpiryFit("exp", T, 100.0, p, k, iv, np.ones_like(k), None))
    surf = Surface(fits)
    # inside range
    assert np.isfinite(surf.iv(0.0, 0.15)).all()
    # outside range -> nan
    assert np.isnan(surf.iv(0.0, 0.05)).all()
    assert np.isnan(surf.iv(0.0, 0.5)).all()


def test_surface_linear_in_T_total_variance():
    p = _true_svi_params()
    fits = []
    for T in (0.1, 0.2):
        k = np.linspace(-0.3, 0.3, 20)
        iv = np.sqrt(p.total_variance(k) / T)
        fits.append(ExpiryFit("exp", T, 100.0, p, k, iv, np.ones_like(k), None))
    surf = Surface(fits)
    w1 = float(np.asarray(surf.total_variance(0.0, 0.1)).ravel()[0])
    w2 = float(np.asarray(surf.total_variance(0.0, 0.2)).ravel()[0])
    wmid = float(np.asarray(surf.total_variance(0.0, 0.15)).ravel()[0])
    assert wmid == pytest.approx(0.5 * (w1 + w2), rel=1e-10)


def test_calendar_violation_detected():
    # decreasing total variance in T at fixed k -> violation
    p_hi = SVIParams(a=0.03, b=0.0, rho=0.0, m=0.0, s=0.1, converged=True, n_points=10)
    p_lo = SVIParams(a=0.01, b=0.0, rho=0.0, m=0.0, s=0.1, converged=True, n_points=10)
    k = np.linspace(-0.2, 0.2, 20)
    f1 = ExpiryFit("a", 0.1, 100.0, p_hi, k, np.full_like(k, 0.3), np.ones_like(k), None)
    f2 = ExpiryFit("b", 0.2, 100.0, p_lo, k, np.full_like(k, 0.3), np.ones_like(k), None)
    assert calendar_violations([f1, f2]) > 0


def test_butterfly_violation_detected_on_bad_params():
    # strongly negative a + pathological wing can push g negative; build huge curvature
    p = SVIParams(a=-0.02, b=0.5, rho=0.0, m=0.0, s=0.001, converged=True, n_points=10)
    k = np.linspace(-0.05, 0.05, 50)
    g = gatheral_g(p, k)
    assert np.any(g < 0)
    f = ExpiryFit("a", 0.1, 100.0, p, k, np.full_like(k, 0.2), np.ones_like(k), None)
    assert butterfly_violations([f]) > 0


def _fit_on(T, k):
    p = _true_svi_params()
    return ExpiryFit("exp", T, 100.0, p, k, np.sqrt(p.total_variance(k) / T), np.ones_like(k), None)


def test_surface_no_extrapolation_in_k():
    # SYNTHETIC: both slices observed on |k| <= 0.1 only
    k = np.linspace(-0.1, 0.1, 21)
    surf = Surface([_fit_on(0.05, k), _fit_on(0.1, k)])
    assert np.isfinite(surf.iv(0.0, 0.075)).all()
    out = surf.iv(np.array([-1.5, -0.11, 0.11, 1.5]), 0.075)
    assert np.isnan(out).all()


def test_surface_k_domain_is_intersection_of_bracketing_slices():
    s1 = _fit_on(0.05, np.linspace(-0.10, 0.10, 21))
    s2 = _fit_on(0.10, np.linspace(-0.20, 0.05, 26))
    surf = Surface([s1, s2])
    # between the slices only the shared range [-0.10, 0.05] is supported
    assert np.isfinite(surf.iv(0.0, 0.075)).all()
    assert np.isnan(surf.iv(0.08, 0.075)).all()
    assert np.isnan(surf.iv(-0.15, 0.075)).all()
    # on a slice, that slice's own observed range applies
    assert np.isfinite(surf.iv(-0.15, 0.10)).all()
    assert np.isfinite(surf.iv(0.08, 0.05)).all()


def test_surface_vectorised_matches_pointwise():
    s1 = _fit_on(0.05, np.linspace(-0.10, 0.10, 21))
    s2 = _fit_on(0.10, np.linspace(-0.20, 0.05, 26))
    surf = Surface([s1, s2])
    K, T = np.meshgrid(np.linspace(-0.2, 0.1, 13), np.linspace(0.04, 0.11, 9))
    grid = surf.total_variance(K, T)
    for idx in np.ndindex(K.shape):
        one = float(np.asarray(surf.total_variance(K[idx], T[idx])).ravel()[0])
        assert (np.isnan(one) and np.isnan(grid[idx])) or one == pytest.approx(grid[idx])


def test_calendar_check_covers_non_adjacent_expiries():
    """SYNTHETIC: the middle expiry is observed on a narrow k range; the outer two cross outside
    it, so an adjacent-pairs-only check would miss the violation."""
    k_wide = np.linspace(-0.2, 0.2, 41)
    k_narrow = np.linspace(-0.05, 0.05, 11)
    p1 = SVIParams(a=0.010, b=0.2, rho=0.0, m=0.0, s=0.05, converged=True, n_points=10)
    p2 = SVIParams(a=0.012, b=0.2, rho=0.0, m=0.0, s=0.05, converged=True, n_points=10)
    p3 = SVIParams(a=0.023, b=0.1, rho=0.0, m=0.0, s=0.05, converged=True, n_points=10)
    f1 = ExpiryFit("a", 0.1, 100.0, p1, k_wide, np.full(41, 0.2), np.ones(41), None)
    f2 = ExpiryFit("b", 0.2, 100.0, p2, k_narrow, np.full(11, 0.2), np.ones(11), None)
    f3 = ExpiryFit("c", 0.3, 100.0, p3, k_wide, np.full(41, 0.2), np.ones(41), None)
    k = np.linspace(-0.05, 0.05, 50)
    assert np.all(p2.total_variance(k) >= p1.total_variance(k))  # adjacent pairs are fine
    assert np.all(p3.total_variance(k) >= p2.total_variance(k))
    assert np.any(p3.total_variance(k_wide) < p1.total_variance(k_wide))  # outer pair crosses
    assert calendar_violations([f1, f2, f3]) > 0
