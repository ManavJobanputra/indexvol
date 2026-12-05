"""Greeks per contract and across the fitted surface.

Units. ``vega`` is per 1.00 of volatility and ``theta`` per year of calendar time (with the forward
held fixed), as returned by :func:`indexvol.pricing.black76_greeks`. Reports also show
``vega_per_volpt = vega / 100`` (price change for a one vol point move) and
``theta_per_day = theta / 365`` (one calendar day), in index points per unit of the underlying.
``delta`` and ``gamma`` are with respect to the forward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from .pricing import black76_greeks_arr


def _with_display_units(g: dict) -> dict:
    g = dict(g)
    g["vega_per_volpt"] = g["vega"] / 100.0
    g["theta_per_day"] = g["theta"] / config.DAYS_PER_YEAR
    return g


def contract_greeks(rows: pd.DataFrame, rate: float) -> pd.DataFrame:
    """Analytic Black-76 Greeks per contract at the contract's own implied vol."""
    g = black76_greeks_arr(rows["forward"], rows["strike"], rows["T"], rate, rows["iv"],
                           (rows["opt_type"] == "C").to_numpy())
    out = rows.copy()
    for name, vals in _with_display_units(g).items():
        out[name] = np.asarray(vals, dtype=float)
    return out


def surface_greeks_at(surface, k, T, r: float, forward, option_type: str = "C") -> dict:
    """Greeks from the fitted surface at (k, T). ``forward`` is the forward at each T (scalar or
    array broadcastable to k), so the strike is ``K = forward * exp(k)``."""
    k = np.atleast_1d(np.asarray(k, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))
    k, T = np.broadcast_arrays(k, T)
    F = np.broadcast_to(np.asarray(forward, dtype=float), k.shape)
    iv = surface.iv(k, T)
    good = np.isfinite(iv) & (iv > 0) & (T > 0)
    g = black76_greeks_arr(F, F * np.exp(k), T, r, np.where(good, iv, np.nan),
                           np.full(k.shape, option_type == "C"))
    return {name: np.where(good, v, np.nan) for name, v in _with_display_units(g).items()}


def forward_curve(fits, T):
    """Forward at maturity T by linear interpolation of ln F between fitted expiries."""
    ts = np.array([f.T for f in fits])
    lf = np.log(np.array([f.forward for f in fits]))
    order = np.argsort(ts)
    return np.exp(np.interp(np.asarray(T, dtype=float), ts[order], lf[order]))
