"""Daily factors on SYNTHETIC surfaces."""

import numpy as np
import pytest
from scipy.special import ndtr

from indexvol.factors import realised_vol, surface_factors
from indexvol.surface import ExpiryFit, Surface
from indexvol.svi import SVIParams


def _surface(b, rho, atm=0.14):
    fits = []
    for days in (10, 40, 120):
        T = days / 365
        k = np.linspace(-0.25, 0.2, 40)
        # m = 0 so w(0) = a + b s; choose a so that the ATM vol is ``atm`` at every T
        p = SVIParams(a=atm * atm * T - b * 0.05, b=b, rho=rho, m=0.0, s=0.05,
                      converged=True, n_points=40)
        fits.append(ExpiryFit(str(days), T, 100.0, p, k, np.sqrt(p.total_variance(k) / T),
                              np.ones_like(k), None))
    return Surface(fits)


def test_flat_surface_has_zero_skew_and_butterfly():
    f = surface_factors(_surface(b=0.0, rho=0.0))
    assert f["atm_30d"] == pytest.approx(0.14, abs=1e-9)
    assert f["rr25_30d"] == pytest.approx(0.0, abs=1e-9)
    assert f["bf25_30d"] == pytest.approx(0.0, abs=1e-9)
    assert f["slope_30_90"] == pytest.approx(0.0, abs=1e-9)


def test_put_skew_gives_negative_risk_reversal_and_positive_butterfly():
    f = surface_factors(_surface(b=0.02, rho=-0.7))
    assert f["rr25_30d"] < 0
    assert f["bf25_30d"] > 0


def test_25_delta_strikes_are_25_delta():
    from indexvol.factors import T30, _delta_strike, _iv
    surf = _surface(b=0.02, rho=-0.7)
    for target, call in ((0.25, True), (-0.25, False)):
        k = _delta_strike(surf, T30, target, call)
        s = _iv(surf, k, T30)
        d1 = (-k + 0.5 * s * s * T30) / (s * np.sqrt(T30))
        assert (ndtr(d1) if call else ndtr(d1) - 1) == pytest.approx(target, abs=1e-8)


def test_realised_vol_of_constant_returns_is_zero_and_window_respected():
    dates = [f"2026-01-{d:02d}" for d in range(1, 26)]
    closes = 100 * np.exp(0.01 * np.arange(25))
    rv = realised_vol(dates, closes.tolist(), window=20)
    assert rv["2026-01-20"] is None
    assert rv["2026-01-21"] == pytest.approx(0.0, abs=1e-12)


def test_realised_vol_scaling():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, 400)
    closes = 100 * np.exp(np.concatenate([[0], np.cumsum(r)]))
    dates = [str(i).zfill(4) for i in range(401)]
    rv = realised_vol(dates, closes.tolist(), window=400)
    assert rv["0400"] == pytest.approx(np.std(r, ddof=1) * np.sqrt(252))


def test_realised_vol_window_is_the_20_returns_ending_on_the_date():
    dates = [f"2026-02-{d:02d}" for d in range(1, 26)]
    r = np.zeros(24)
    r[20] = 0.05  # the return from session 21 to session 22 (index 21)
    closes = 100 * np.exp(np.concatenate([[0.0], np.cumsum(r)]))
    rv = realised_vol(dates, closes.tolist(), window=20)
    assert rv["2026-02-21"] == pytest.approx(0.0, abs=1e-12)  # window ends before the jump
    assert rv["2026-02-22"] > 0  # window now includes the return into this session
