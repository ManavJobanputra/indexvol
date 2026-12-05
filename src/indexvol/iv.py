"""Implied volatility inversion.

Vectorised safeguarded Newton inside a bisection bracket, inverting on the out-of-the-money
side / time value to limit cancellation. A scalar wrapper returns ``nan`` on failure; the
vectorised API also returns a reason code per contract.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

REASON_OK = "ok"
REASON_BELOW_INTRINSIC = "below_intrinsic"
REASON_ABOVE_BOUND = "above_bound"
REASON_EXPIRED = "expired"
REASON_NO_CONVERGENCE = "no_convergence"


def _undiscounted_bounds(F, K, T, option_type):
    if option_type == "C":
        lo = max(F - K, 0.0)
        hi = F
    else:
        lo = max(K - F, 0.0)
        hi = K
    return lo, hi


def _black76_undisc_vec(F, K, T, sigma, option_type):
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_sqrt_t = sigma * np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
        d2 = d1 - vol_sqrt_t
    if option_type == "C":
        return F * ndtr(d1) - K * ndtr(d2)
    return K * ndtr(-d2) - F * ndtr(-d1)


def _vega_undisc_vec(F, K, T, sigma):
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_sqrt_t = sigma * np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
        pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    return F * pdf * np.sqrt(T)


def implied_vol_vec(price, F, K, T, r, option_type):
    """Vectorised implied vol.

    Returns ``(vol, reason)`` where ``vol`` is a float array (nan where not ok) and
    ``reason`` is an object array of reason codes.
    """
    price = np.atleast_1d(np.asarray(price, dtype=float))
    F = np.atleast_1d(np.asarray(F, dtype=float))
    K = np.atleast_1d(np.asarray(K, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))
    r = np.atleast_1d(np.asarray(r, dtype=float))
    n = max(price.size, F.size, K.size, T.size, r.size)
    price, F, K, T, r = np.broadcast_arrays(price, F, K, T, r)
    price = price.ravel().astype(float)
    F = F.ravel().astype(float)
    K = K.ravel().astype(float)
    T = T.ravel().astype(float)
    r = r.ravel().astype(float)
    n = price.size

    vol = np.full(n, np.nan)
    reason = np.full(n, REASON_OK, dtype=object)

    disc = np.exp(-r * T)
    with np.errstate(invalid="ignore", divide="ignore"):
        undisc_price = price / disc

    expired = (
        ~np.isfinite(T) | (T <= 0) | ~np.isfinite(price)
        | ~np.isfinite(F) | (F <= 0) | (K <= 0)
    )
    reason[expired] = REASON_EXPIRED
    vol[expired] = np.nan

    for i in range(n):
        if not reason[i] == REASON_OK:
            continue
        lo, hi = _undiscounted_bounds(F[i], K[i], T[i], option_type)
        p = undisc_price[i]
        tol = 1e-10 * max(1.0, hi)
        if not np.isfinite(p) or p <= lo + tol:
            reason[i] = REASON_BELOW_INTRINSIC
            continue
        if p >= hi - tol:
            reason[i] = REASON_ABOVE_BOUND
            continue
        lo_b = max(lo + tol, 0.0)
        hi_b = hi - tol
        if p <= lo_b:
            reason[i] = REASON_BELOW_INTRINSIC
            continue
        if p >= hi_b:
            reason[i] = REASON_ABOVE_BOUND
            continue

        sigma_lo, sigma_hi = 1e-6, 5.0
        f_lo = _black76_undisc_vec(F[i], K[i], T[i], sigma_lo, option_type) - p
        f_hi = _black76_undisc_vec(F[i], K[i], T[i], sigma_hi, option_type) - p
        if f_lo > 0 or f_hi < 0:
            reason[i] = REASON_NO_CONVERGENCE
            continue

        sigma = 0.5 * (sigma_lo + sigma_hi)
        converged = False
        for _ in range(100):
            f = _black76_undisc_vec(F[i], K[i], T[i], sigma, option_type) - p
            if abs(f) < 1e-9 * max(1.0, p):
                converged = True
                break
            if f > 0:
                sigma_hi = sigma
            else:
                sigma_lo = sigma
            v = _vega_undisc_vec(F[i], K[i], T[i], sigma)
            if v > 1e-14:
                step = sigma - f / v
            else:
                step = -1.0
            if step <= sigma_lo or step >= sigma_hi or not np.isfinite(step):
                step = 0.5 * (sigma_lo + sigma_hi)
            if abs(step - sigma) < 1e-12:
                sigma = step
                converged = True
                break
            sigma = step

        if converged:
            vol[i] = sigma
        else:
            # final bracket midpoint as best estimate; verify residual
            sigma = 0.5 * (sigma_lo + sigma_hi)
            f = _black76_undisc_vec(F[i], K[i], T[i], sigma, option_type) - p
            if abs(f) < 1e-6 * max(1.0, p):
                vol[i] = sigma
            else:
                reason[i] = REASON_NO_CONVERGENCE

    return vol, reason


def implied_vol(price, F, K, T, r, option_type):
    """Scalar implied volatility; ``nan`` if outside bounds, expired, or no solution."""
    vol, reason = implied_vol_vec(price, F, K, T, r, option_type)
    v = float(vol[0])
    if reason[0] != REASON_OK or not np.isfinite(v):
        return float("nan")
    return v
