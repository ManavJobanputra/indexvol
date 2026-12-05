"""A VIX-style 30-day model-free variance index from the end-of-day NIFTY option strip.

Follows NSE's published India VIX method (NSE white paper "India VIX", sections 3-6, and the
"India VIX computation methodology" note), with the differences forced by this data set:

- expiries: near and next month, rolling to next and far with 3 trading days to the near expiry.
  Same here; the monthly expiries are the NIFTY futures expiries.
- forward F: NSE uses the latest traded price of the same-month future; here its close price.
- K0: first strike below F. Same.
- Q(K): NSE uses bid/ask mids of OTM options (call/put average at K0), drops quotes whose spread
  exceeds 30% of the mid and fills them, or missing strikes, with a natural cubic spline between
  valid strikes. Here: close prices of traded OTM options (call/put average at K0); untraded
  strikes filled by the same spline. No spread filter is possible: the data has no bid/ask.
- rate R: NSE uses NSE MIBOR of matching tenor (30 or 90 days); here the RBI repo rate in force.
- time T: NSE counts minutes to 15:30 on expiry over 525,600. At a 15:30 close that equals
  calendar days / 365, which is what we use.

Per expiry:  sigma^2 = (2/T) sum_i (dK_i / K_i^2) e^{RT} Q(K_i) - (1/T) (F/K0 - 1)^2
30-day:      sigma^2 = {T1 s1^2 (N2 - N30)/(N2 - N1) + T2 s2^2 (N30 - N1)/(N2 - N1)} N365/N30
             (N1, N2: days to the two expiries; N30 = 30; N365 = 365)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from . import config
from .clean import futures_rows, option_rows

ROLL_TRADING_DAYS = 3
N30, N365 = 30.0, 365.0  # in days; the minute counts in NSE's formula scale out


def _strip(opts: pd.DataFrame, F: float):
    """(strikes, Q) for one expiry from traded closes; None if fewer than 3 knot points."""
    strikes = np.sort(opts["strike"].unique())
    below = strikes[strikes <= F]
    if below.size == 0:
        return None
    k0 = below.max()
    traded = opts[opts["volume"] > 0]
    calls = traded[traded["opt_type"] == "C"].set_index("strike")["close"]
    puts = traded[traded["opt_type"] == "P"].set_index("strike")["close"]
    q = {}
    for K in strikes:
        if K < k0 and K in puts.index:
            q[K] = float(puts[K])
        elif K > k0 and K in calls.index:
            q[K] = float(calls[K])
        elif K == k0 and K in calls.index and K in puts.index:
            q[K] = 0.5 * (float(calls[K]) + float(puts[K]))
    if len(q) < 3:
        return None
    knots = np.array(sorted(q))
    # strikes between the outermost knots that have no usable price: natural cubic spline
    grid = strikes[(strikes >= knots.min()) & (strikes <= knots.max())]
    spline = CubicSpline(knots, [q[k] for k in knots], bc_type="natural")
    # a spline-filled price can dip below zero between far-OTM knots; a price is never negative
    Q = np.array([q[K] if K in q else max(float(spline(K)), 0.0) for K in grid])
    return grid, Q, float(k0)


def expiry_variance(strikes, Q, F, K0, T, R) -> float:
    """NSE/CBOE single-expiry variance (Equation 3 of the NSE white paper)."""
    K = np.asarray(strikes, dtype=float)
    Q = np.asarray(Q, dtype=float)
    dK = np.empty_like(K)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    s = np.sum(dK / K ** 2 * np.exp(R * T) * Q)
    return float(2.0 / T * s - (F / K0 - 1.0) ** 2 / T)


def interpolate_30d(T1, s1sq, T2, s2sq) -> float:
    """NSE Section 6: interpolate the two variances to 30 days, return sigma (decimal)."""
    n1, n2 = T1 * N365, T2 * N365
    var = (T1 * s1sq * (n2 - N30) / (n2 - n1) + T2 * s2sq * (N30 - n1) / (n2 - n1)) * N365 / N30
    return float(np.sqrt(var)) if var > 0 else float("nan")


def _trading_days_between(trade_date: str, expiry: str, sessions: list[str] | None) -> int:
    if sessions:
        later = [d for d in sessions if trade_date < d <= expiry]
        if later and max(sessions) >= expiry:
            return len(later)
    one = np.timedelta64(1, "D")
    return int(np.busday_count(np.datetime64(trade_date, "D") + one,
                               np.datetime64(expiry, "D") + one))


def vix_replica(df: pd.DataFrame, date: str, symbol: str = "NIFTY",
                sessions: list[str] | None = None, rate: float | None = None) -> dict:
    """VIX-style 30-day vol from one bhavcopy. ``sessions`` (known trading dates) sharpens the
    3-trading-day roll rule; without it weekdays are counted."""
    rate = config.rate_for(date) if rate is None else rate
    fut = futures_rows(df, symbol).dropna(subset=["fut_close"])
    exps = sorted(e for e in fut["expiry"] if e > date)
    if exps and _trading_days_between(date, exps[0], sessions) <= ROLL_TRADING_DAYS:
        exps = exps[1:]
    if len(exps) < 2:
        return {"vix_replica": None, "reason": "fewer than two futures expiries"}
    near, nxt = exps[0], exps[1]
    opts = option_rows(df, symbol)
    opts = opts[opts["close"] > 0]
    out = {"near": near, "next": nxt}
    parts = []
    for e in (near, nxt):
        F = float(fut.loc[fut["expiry"] == e, "fut_close"].iloc[0])
        T = (pd.Timestamp(e) - pd.Timestamp(date)).days / config.DAYS_PER_YEAR
        strip = _strip(opts[opts["expiry"] == e], F)
        if strip is None:
            return {**out, "vix_replica": None, "reason": f"fewer than 3 knot points for {e}"}
        K, Q, K0 = strip
        parts.append((T, expiry_variance(K, Q, F, K0, T, rate), len(K)))
    (T1, s1, n1), (T2, s2, n2) = parts
    return {**out, "T1_days": round(T1 * 365), "T2_days": round(T2 * 365),
            "sigma_near": float(np.sqrt(max(s1, 0))), "sigma_next": float(np.sqrt(max(s2, 0))),
            "n_strikes_near": n1, "n_strikes_next": n2,
            "vix_replica": interpolate_30d(T1, s1, T2, s2)}
