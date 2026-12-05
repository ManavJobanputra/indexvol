"""Raw SVI parameterisation of the implied volatility smile in total variance.

w(k) = a + b * (rho*(k - m) + sqrt((k - m)^2 + s^2)),  k = ln(K/F)

Fit is vega-weighted bounded least squares with a fixed random seed and multi-start.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import config


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    s: float
    converged: bool
    n_points: int

    def total_variance(self, k):
        k = np.asarray(k, dtype=float)
        return self.a + self.b * (
            self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.s ** 2)
        )


def svi_w(params: SVIParams, k):
    return params.total_variance(k)


def _unpack(theta):
    a, b, rho, m, log_s = theta
    return a, b, rho, m, np.exp(log_s)


def _residuals(theta, k, w_target, weights):
    a, b, rho, m, s = _unpack(theta)
    w = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s ** 2))
    return np.sqrt(weights) * (w - w_target)


def _jacobian(theta, k, w_target, weights):
    a, b, rho, m, log_s = theta
    s = np.exp(log_s)
    u = k - m
    q = np.sqrt(u * u + s * s)
    sw = np.sqrt(weights)
    # partial derivatives of w wrt (a, b, rho, m, log_s)
    dw_da = np.ones_like(k)
    dw_db = rho * u + q
    dw_drho = b * u
    dw_dm = -b * (rho + u / q)
    dw_dlogs = b * s * s / q
    return sw[:, None] * np.column_stack([dw_da, dw_db, dw_drho, dw_dm, dw_dlogs])


def fit_svi(k, iv, T, vega=None, n_starts: int = 6, seed: int = 12345) -> SVIParams:
    """Fit raw SVI to total variance points. ``iv`` in decimals, ``T`` in years."""
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    T = float(T)
    mask = np.isfinite(k) & np.isfinite(iv) & (iv > 0)
    k = k[mask]
    iv = iv[mask]
    n = k.size
    if n < config.MIN_STRIKES_FOR_SVI:
        return SVIParams(np.nan, np.nan, np.nan, np.nan, np.nan, False, n)
    w_target = iv * iv * T
    if vega is not None:
        vega = np.asarray(vega, dtype=float)[mask]
        weights = np.where(np.isfinite(vega) & (vega > 0), vega, np.nanmedian(vega))
    else:
        weights = np.ones_like(k)
    weights = np.clip(weights, np.nanmin(weights), np.inf)
    weights = weights / np.nanmax(weights)

    rng = np.random.default_rng(seed)
    w_med = float(np.median(w_target))
    k_range = float(np.max(k) - np.min(k)) + 1e-6
    lo = np.array([-2.0 * abs(w_med) - 1.0, 1e-6, -0.999, k.min() - k_range, np.log(1e-4)])
    hi = np.array(
        [np.max(w_target) + 1.0, 5.0, 0.999, k.max() + k_range, np.log(2.0 * k_range + 1.0)]
    )

    best = None
    best_cost = np.inf
    # deterministic baseline start plus random multi-starts
    starts = [np.array([max(w_med, 1e-4), 0.1, -0.3, 0.0, np.log(0.1)])]
    for _ in range(n_starts - 1):
        starts.append(
            np.array([
                rng.uniform(lo[0] * 0.3, max(w_med, 1e-4)),
                rng.uniform(1e-3, 1.0),
                rng.uniform(-0.9, 0.5),
                rng.uniform(k.min(), k.max()),
                rng.uniform(np.log(0.02), np.log(max(0.05, k_range))),
            ])
        )
    bounds = (lo, hi)
    for x0 in starts:
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        try:
            res = least_squares(
                _residuals, x0, args=(k, w_target, weights), bounds=bounds,
                jac=_jacobian, method="trf", max_nfev=2000, xtol=1e-12, ftol=1e-12, gtol=1e-12,
            )
        except (ValueError, np.linalg.LinAlgError):
            continue
        if res.cost < best_cost:
            best_cost = res.cost
            best = res.x
    if best is None:
        return SVIParams(np.nan, np.nan, np.nan, np.nan, np.nan, False, n)
    a, b, rho, m, s = _unpack(best)
    s = float(s)
    converged = bool(
        best_cost < np.inf and b >= 0 and abs(rho) < 1 and s > 0
        and a + b * s * np.sqrt(1 - rho ** 2) >= -1e-12
    )
    return SVIParams(float(a), float(b), float(rho), float(m), s, converged, n)


def iv_from_total_variance(w, T):
    w = np.asarray(w, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.maximum(w, 0.0) / T)


def gatheral_g(params: SVIParams, k, dk: float = 1e-4) -> np.ndarray:
    """Gatheral's g(k) for the butterfly check; g >= 0 required for no arbitrage."""
    k = np.asarray(k, dtype=float)

    def w(kk):
        return params.total_variance(kk)

    w0 = w(k)
    wp = (w(k + dk) - w(k - dk)) / (2 * dk)
    wpp = (w(k + dk) - 2 * w0 + w(k - dk)) / (dk * dk)
    term = (1 - k * wp / (2 * w0)) ** 2 - (wp * wp / 4) * (1 / w0 + 0.25) + wpp / 2
    return term
