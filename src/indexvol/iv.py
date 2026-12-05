"""Implied volatility inversion.

Safeguarded Newton inside a shrinking bisection bracket, run on whole arrays at once (one
NumPy pass per iteration, no Python loop over contracts). Each contract is inverted through its
out-of-the-money counterpart: by put-call parity an in-the-money call's time value equals the
price of the out-of-the-money put at the same strike, so we invert ``price - intrinsic`` with the
OTM option type. That avoids subtracting two large numbers to recover a small time value.

A scalar wrapper returns ``nan`` on failure; the vectorised API also returns a reason code.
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

SIGMA_LO, SIGMA_HI = 1e-6, 5.0
MAX_ITER = 100
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _otm_undisc(F, K, T, sigma, is_call):
    """Undiscounted Black-76 price of a call (is_call) or put, elementwise."""
    with np.errstate(divide="ignore", invalid="ignore"):
        vst = sigma * np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vst
        d2 = d1 - vst
    call = F * ndtr(d1) - K * ndtr(d2)
    put = K * ndtr(-d2) - F * ndtr(-d1)
    vega = F * np.exp(-0.5 * d1 * d1) * _INV_SQRT_2PI * np.sqrt(T)
    return np.where(is_call, call, put), vega


def implied_vol_vec(price, F, K, T, r, option_type):
    """Vectorised implied vol for options of one type (``"C"`` or ``"P"``).

    Returns ``(vol, reason)``: ``vol`` is a float array (nan where not ok) and ``reason`` an object
    array of reason codes.
    """
    if option_type not in ("C", "P"):
        raise ValueError(f"option_type must be 'C' or 'P', got {option_type!r}")
    arrs = np.broadcast_arrays(*(np.atleast_1d(np.asarray(x, dtype=float))
                                 for x in (price, F, K, T, r)))
    price, F, K, T, r = (a.ravel().astype(float) for a in arrs)
    n = price.size
    vol = np.full(n, np.nan)
    reason = np.full(n, REASON_OK, dtype=object)

    expired = (~np.isfinite(T) | (T <= 0) | ~np.isfinite(price) | ~np.isfinite(F)
               | (F <= 0) | ~np.isfinite(K) | (K <= 0) | ~np.isfinite(r))
    reason[expired] = REASON_EXPIRED
    live = ~expired

    with np.errstate(invalid="ignore", over="ignore"):
        p_u = price * np.exp(r * T)  # undiscounted price
    is_call_in = option_type == "C"
    intrinsic = np.maximum(F - K, 0.0) if is_call_in else np.maximum(K - F, 0.0)
    upper = F if is_call_in else K
    tol = 1e-10 * np.maximum(1.0, upper)
    below = live & ((p_u <= intrinsic + tol) | ~np.isfinite(p_u))
    above = live & ~below & (p_u >= upper - tol)
    reason[below] = REASON_BELOW_INTRINSIC
    reason[above] = REASON_ABOVE_BOUND
    idx = np.where(live & ~below & ~above)[0]
    if idx.size == 0:
        return vol, reason

    f_, k_, t_ = F[idx], K[idx], T[idx]
    target = p_u[idx] - intrinsic[idx]  # time value = price of the OTM option at this strike
    otm_call = k_ >= f_  # OTM side: call above the forward, put below
    lo = np.full(idx.size, SIGMA_LO)
    hi = np.full(idx.size, SIGMA_HI)
    f_lo = _otm_undisc(f_, k_, t_, lo, otm_call)[0] - target
    f_hi = _otm_undisc(f_, k_, t_, hi, otm_call)[0] - target
    bracketed = (f_lo <= 0) & (f_hi >= 0)

    # Start from the Brenner-Subrahmanyam ATM approximation, clipped into the bracket.
    sigma = np.clip(np.sqrt(2.0 * np.pi / t_) * target / f_, 0.05, 1.0)
    done = ~bracketed
    ok = np.zeros(idx.size, dtype=bool)
    ftol = 1e-12 * np.maximum(1.0, target) + 8.0 * np.finfo(float).eps * (f_ + k_)
    for _ in range(MAX_ITER):
        act = ~done
        if not act.any():
            break
        s = sigma[act]
        val, vega = _otm_undisc(f_[act], k_[act], t_[act], s, otm_call[act])
        diff = val - target[act]
        conv = np.abs(diff) <= ftol[act]
        lo_a, hi_a = lo[act], hi[act]
        lo_a = np.where(diff < 0, s, lo_a)
        hi_a = np.where(diff > 0, s, hi_a)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = s - diff / vega
        use_bisect = ~np.isfinite(newton) | (newton <= lo_a) | (newton >= hi_a) | (vega < 1e-300)
        step = np.where(use_bisect, 0.5 * (lo_a + hi_a), newton)
        small = np.abs(step - s) < 1e-13 * np.maximum(1.0, s)
        sigma[act] = np.where(conv, s, step)
        lo[act], hi[act] = lo_a, hi_a
        newly = conv | small
        ok_idx = np.where(act)[0][newly]
        ok[ok_idx] = True
        done[ok_idx] = True

    # Unconverged but bracketed: accept the bracket midpoint only if its residual is tiny.
    left = ~ok & bracketed
    if left.any():
        mid = 0.5 * (lo[left] + hi[left])
        res = _otm_undisc(f_[left], k_[left], t_[left], mid, otm_call[left])[0] - target[left]
        good = np.abs(res) < 1e-6 * np.maximum(1.0, target[left])
        sigma[np.where(left)[0][good]] = mid[good]
        ok[np.where(left)[0][good]] = True

    vol[idx[ok]] = sigma[ok]
    reason[idx[~ok]] = REASON_NO_CONVERGENCE
    return vol, reason


def implied_vol(price, F, K, T, r, option_type):
    """Scalar implied volatility; ``nan`` if outside bounds, expired, or no solution."""
    vol, reason = implied_vol_vec(price, F, K, T, r, option_type)
    v = float(vol[0])
    if reason[0] != REASON_OK or not np.isfinite(v):
        return float("nan")
    return v
