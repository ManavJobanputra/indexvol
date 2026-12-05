"""Greek computation helpers used by reports and plots."""

from __future__ import annotations

import numpy as np

from .pricing import black76_greeks


def contract_greeks(rows):
    """Attach analytic Black-76 greeks per contract using the fitted/observed IV."""
    out = rows.copy()
    deltas, gammas, vegas, thetas = [], [], [], []
    for row in rows.itertuples(index=False):
        g = black76_greeks(
            float(row.forward), float(row.strike), float(row.T), 0.055, float(row.iv),
            "C" if row.opt_type == "C" else "P",
        )
        deltas.append(g["delta"])
        gammas.append(g["gamma"])
        vegas.append(g["vega"])
        thetas.append(g["theta"])
    out["delta"] = deltas
    out["gamma"] = gammas
    out["vega"] = vegas
    out["theta"] = thetas
    return out


def surface_greeks_at(surface, k, T, r: float, option_type: str = "C"):
    """Greeks from the fitted surface at (k, T) for a unit forward.

    Returns arrays for delta, gamma, vega, theta. Uses the surface IV at (k, T).
    """
    k = np.atleast_1d(np.asarray(k, dtype=float))
    T = np.atleast_1d(np.asarray(T, dtype=float))
    k, T = np.broadcast_arrays(k, T)
    iv = surface.iv(k, T)
    K = np.exp(k)
    delta = np.full(k.shape, np.nan)
    gamma = np.full(k.shape, np.nan)
    vega = np.full(k.shape, np.nan)
    theta = np.full(k.shape, np.nan)
    for idx in np.ndindex(k.shape):
        s = iv[idx]
        if not np.isfinite(s) or s <= 0 or T[idx] <= 0:
            continue
        g = black76_greeks(1.0, float(K[idx]), float(T[idx]), r, float(s), option_type)
        delta[idx] = g["delta"]
        gamma[idx] = g["gamma"]
        vega[idx] = g["vega"]
        theta[idx] = g["theta"]
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}
