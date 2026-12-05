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


def weighted_median(values, weights) -> float:
    """Smallest value at which the cumulative weight reaches half the total."""
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return float("nan")
    v, w = v[ok], w[ok]
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cum = np.cumsum(w)
    return float(v[np.searchsorted(cum, 0.5 * cum[-1])])


def liquid_parity_forward(strikes, call_prices, put_prices, call_volume, put_volume, T, r,
                          centre, n_pairs: int = 10, min_pairs: int = 3) -> float:
    """Parity forward from the ``n_pairs`` strikes nearest ``centre``, as a weighted median of
    ``K + e^{rT}(C - P)`` with weight min(call volume, put volume): parity needs both legs, so a
    pair is only as reliable as its thinner leg. Run twice, re-centred on the first estimate.
    Fewer than ``min_pairs`` pairs gives NaN: a median of one or two prints is not robust."""
    K = np.asarray(strikes, dtype=float)
    if K.size < min_pairs:
        return float("nan")
    implied = K + np.exp(r * T) * (np.asarray(call_prices, float) - np.asarray(put_prices, float))
    weight = np.minimum(np.asarray(call_volume, float), np.asarray(put_volume, float))
    est = float(centre)
    for _ in range(2):
        idx = np.argsort(np.abs(K - est), kind="mergesort")[:n_pairs]
        new = weighted_median(implied[idx], weight[idx])
        if not np.isfinite(new):
            return float("nan")
        est = new
    return est
