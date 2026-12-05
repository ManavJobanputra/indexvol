"""SSVI joint surface. SYNTHETIC smiles only."""

import numpy as np

from indexvol.arbitrage import butterfly_violations, calendar_violations
from indexvol.ssvi import SSVISlice, _phi, fit_ssvi
from indexvol.surface import ExpiryFit


def _truth(rho=-0.6, eta=1.2, gamma=0.4, thetas=(0.0006, 0.0015, 0.004, 0.009)):
    return [SSVISlice(theta=t, rho=rho, phi=float(_phi(t, eta, gamma))) for t in thetas]


def test_ssvi_recovers_synthetic_surface():
    Ts = np.array([7, 21, 60, 140]) / 365
    k = np.linspace(-0.15, 0.1, 30)
    data = [(T, k, np.sqrt(s.total_variance(k) / T), np.ones_like(k))
            for T, s in zip(Ts, _truth(), strict=True)]
    fit = fit_ssvi(data, weighting="iv")
    assert abs(fit.rho + 0.6) < 0.02 and abs(fit.eta - 1.2) < 0.05
    for s_fit, s_true in zip(fit.slices(), _truth(), strict=True):
        assert np.allclose(s_fit.total_variance(k), s_true.total_variance(k), rtol=2e-3)


def test_ssvi_fit_has_no_butterfly_or_calendar_violations_on_noisy_data():
    rng = np.random.default_rng(3)
    Ts = np.array([4, 11, 32, 95]) / 365
    k = np.linspace(-0.12, 0.08, 25)
    data = []
    for T, s in zip(Ts, _truth(), strict=True):
        iv = np.sqrt(s.total_variance(k) / T) * (1 + 0.02 * rng.standard_normal(k.size))
        data.append((T, k, iv, np.ones_like(k)))
    fit = fit_ssvi(data, weighting="iv")
    assert fit.eta * (1 + abs(fit.rho)) <= 2 + 1e-12
    assert np.all(np.diff(fit.thetas) > 0)
    fits = [ExpiryFit(str(i), T, 100.0, s, k, d[2], np.ones_like(k), None)
            for i, (T, s, d) in enumerate(zip(Ts, fit.slices(), data, strict=True))]
    assert butterfly_violations(fits) == 0
    assert calendar_violations(fits) == 0
