"""Daily surface factors and realised volatility.

From each day's fitted surface (no extrapolation, so a factor is missing when the surface does not
cover the point it needs):

- ``atm_30d``: implied vol at k = 0, T = 30 days.
- ``rr25_30d``: 25-delta risk reversal at 30 days, vol(25-delta call) - vol(25-delta put).
- ``bf25_30d``: 25-delta butterfly at 30 days, (vol(25d call) + vol(25d put)) / 2 - atm_30d.
- ``slope_30_90``: ATM vol at 90 days minus ATM vol at 30 days.

Deltas are forward (undiscounted) Black-76 deltas, N(d1) for the call and N(d1) - 1 for the put,
each evaluated at its own smile vol, so the 25-delta strike is found by a 1-D root search in k.

Realised vol on session t: annualised standard deviation (sqrt(252) scaling) of the 20 daily log
changes of the index close (``UndrlygPric``) ending at t, i.e. from session t-20 to t. Holidays are
not sessions, so consecutive sessions give one-day returns.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from . import config

T30 = 30.0 / config.DAYS_PER_YEAR
T90 = 90.0 / config.DAYS_PER_YEAR
RV_WINDOW = 20
TRADING_DAYS = 252


def _iv(surface, k, T) -> float:
    return float(np.asarray(surface.iv(k, T)).ravel()[0])


def _delta_strike(surface, T, target: float, call: bool):
    """k where the forward delta equals ``target`` (0.25 call, -0.25 put); None if not covered."""
    k_lo, k_hi = surface.k_domain(np.array([T]))
    k_lo, k_hi = float(k_lo[0]), float(k_hi[0])
    if not np.isfinite(k_lo):
        return None

    def f(k):
        s = _iv(surface, k, T)
        d1 = (-k + 0.5 * s * s * T) / (s * np.sqrt(T))
        return (ndtr(d1) if call else ndtr(d1) - 1.0) - target

    a, b = (0.0, k_hi) if call else (k_lo, 0.0)
    try:
        fa, fb = f(a), f(b)
    except (ValueError, ZeroDivisionError):
        return None
    if not (np.isfinite(fa) and np.isfinite(fb)) or fa * fb > 0:
        return None
    return brentq(f, a, b, xtol=1e-10)


def surface_factors(surface) -> dict:
    out = {"atm_30d": None, "rr25_30d": None, "bf25_30d": None, "slope_30_90": None}
    if not surface.fits:
        return out
    atm30 = _iv(surface, 0.0, T30)
    if np.isfinite(atm30):
        out["atm_30d"] = atm30
        kc = _delta_strike(surface, T30, 0.25, call=True)
        kp = _delta_strike(surface, T30, -0.25, call=False)
        if kc is not None and kp is not None:
            vc, vp = _iv(surface, kc, T30), _iv(surface, kp, T30)
            out["rr25_30d"] = vc - vp
            out["bf25_30d"] = 0.5 * (vc + vp) - atm30
        atm90 = _iv(surface, 0.0, T90)
        if np.isfinite(atm90):
            out["slope_30_90"] = atm90 - atm30
    return out


def realised_vol(dates: list[str], closes: list[float], window: int = RV_WINDOW) -> dict:
    """Trailing realised vol per date (None until ``window`` returns are available)."""
    order = np.argsort(dates)
    d = [dates[i] for i in order]
    c = np.array([closes[i] for i in order], dtype=float)
    r = np.diff(np.log(c))
    out = {d[0]: None}
    for i in range(1, len(d)):
        if i >= window:
            out[d[i]] = float(np.std(r[i - window:i], ddof=1) * np.sqrt(TRADING_DAYS))
        else:
            out[d[i]] = None
    return out
