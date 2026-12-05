"""Put-call parity forward extraction."""

from __future__ import annotations

import numpy as np


def parity_forward(strikes, call_prices, put_prices, T, r):
    """Median over strikes of ``K + exp(rT) * (C - P)``, ignoring non-finite pairs."""
    strikes = np.asarray(strikes, dtype=float).ravel()
    calls = np.asarray(call_prices, dtype=float).ravel()
    puts = np.asarray(put_prices, dtype=float).ravel()
    n = min(strikes.size, calls.size, puts.size)
    strikes, calls, puts = strikes[:n], calls[:n], puts[:n]
    with np.errstate(invalid="ignore"):
        implied = strikes + np.exp(r * T) * (calls - puts)
    valid = np.isfinite(implied) & np.isfinite(strikes) & np.isfinite(calls) & np.isfinite(puts)
    if not valid.any():
        return float("nan")
    return float(np.median(implied[valid]))
