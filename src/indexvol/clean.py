"""Cleaning of one bhavcopy snapshot into usable option rows with forwards and IVs."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config
from .forward import liquid_parity_forward
from .iv import REASON_OK, implied_vol_vec
from .pricing import black76_price

OPTION_TYPE_MAP = {"CE": "C", "PE": "P"}


@dataclass
class Snapshot:
    date: str
    symbol: str
    n_rows: int
    rows: pd.DataFrame
    rate: float = float("nan")
    forwards: dict[str, float] = field(default_factory=dict)
    forward_method: dict[str, str] = field(default_factory=dict)
    forward_table: list[dict] = field(default_factory=list)
    drop_reasons: dict[str, int] = field(default_factory=dict)


def _to_float(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def option_rows(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Raw IDO rows for a symbol, coerced to numeric fields. ``n_rows`` counts these."""
    sub = df[(df["FinInstrmTp"] == "IDO") & (df["TckrSymb"] == symbol)].copy()
    out = pd.DataFrame(
        {
            "expiry": sub["XpryDt"],
            "strike": _to_float(sub["StrkPric"]),
            "opt_type": sub["OptnTp"].map(OPTION_TYPE_MAP),
            "close": _to_float(sub["ClsPric"]),
            "settle": _to_float(sub["SttlmPric"]),
            "underlying": _to_float(sub["UndrlygPric"]),
            "volume": _to_float(sub["TtlTradgVol"]),
            "open_interest": _to_float(sub["OpnIntrst"]),
        }
    )
    return out


def futures_rows(df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    sub = df[(df["FinInstrmTp"] == "IDF") & (df["TckrSymb"] == symbol)].copy()
    return pd.DataFrame(
        {
            "expiry": sub["XpryDt"],
            "fut_close": _to_float(sub["ClsPric"]),
            "volume": _to_float(sub["TtlTradgVol"]),
        }
    )


def _parity_pairs(grp: pd.DataFrame):
    """Strikes where both a call and a put traded: (K, C, P, call volume, put volume)."""
    calls = grp[grp["opt_type"] == "C"].set_index("strike")
    puts = grp[grp["opt_type"] == "P"].set_index("strike")
    common = np.sort(np.asarray(calls.index.intersection(puts.index), dtype=float))
    if common.size == 0:
        return None
    c, p = calls.loc[common], puts.loc[common]
    return (common, c["close"].to_numpy(), p["close"].to_numpy(), c["volume"].to_numpy(),
            p["volume"].to_numpy())


def _interp_futures_forward(futures: pd.DataFrame, T: float, trade_date: str) -> float | None:
    """Linearly interpolate log-forward in T using available futures expiries."""
    if futures.empty:
        return None
    fdates = pd.to_datetime(futures["expiry"])
    t_f = (fdates - pd.Timestamp(trade_date)).dt.days.to_numpy() / config.DAYS_PER_YEAR
    valid = np.isfinite(t_f) & (t_f > 0) & futures["fut_close"].notna().to_numpy()
    if not valid.any():
        return None
    t_f = t_f[valid]
    logf = np.log(futures["fut_close"].to_numpy()[valid])
    order = np.argsort(t_f)
    t_f, logf = t_f[order], logf[order]
    if T <= t_f[0]:
        return float(np.exp(np.interp(T, t_f, logf)))
    if T >= t_f[-1]:
        return None
    return float(np.exp(np.interp(T, t_f, logf)))


def build_snapshot(df: pd.DataFrame, symbol: str, date: str, rate: float | None = None) -> Snapshot:
    """Clean one symbol's rows for one trade date and attach forward, T, IV.

    ``rate`` defaults to the RBI repo rate in force on ``date`` (``config.rate_for``).
    """
    rate = config.rate_for(date) if rate is None else float(rate)
    opts = option_rows(df, symbol)
    n_rows = len(opts)
    drops: dict[str, int] = {}

    def drop(mask: pd.Series, reason: str) -> None:
        nonlocal opts
        cnt = int(mask.sum())
        if cnt:
            drops[reason] = drops.get(reason, 0) + cnt
        opts = opts[~mask].copy()

    drop(~(opts["volume"] > 0), "zero_volume")
    drop(~(opts["close"] > 0), "non_positive_price")
    drop(opts["expiry"].isna(), "missing_expiry")
    trade_ts = pd.Timestamp(date)
    exp_ts = pd.to_datetime(opts["expiry"], errors="coerce")
    opts = opts.assign(exp_ts=exp_ts)
    drop(opts["exp_ts"].isna() | (opts["exp_ts"] <= trade_ts), "expired")
    drop(opts["opt_type"].isna(), "bad_option_type")

    opts["T"] = (opts["exp_ts"] - trade_ts).dt.days.astype(float) / config.DAYS_PER_YEAR

    futures = futures_rows(df, symbol)
    forwards: dict[str, float] = {}
    fwd_method: dict[str, str] = {}
    fwd_table: list[dict] = []
    underlyings = opts["underlying"].dropna()
    F_guess_underlying = float(underlyings.median()) if not underlyings.empty else np.nan

    # futures closes per expiry for fallback
    fut_by_exp = futures.set_index("expiry")["fut_close"].to_dict()

    for expiry, grp in opts.groupby("expiry"):
        T = float(grp["T"].iloc[0])
        # centre the pair search on the same-expiry future if there is one, else on the index
        fut_centre = fut_by_exp.get(expiry)
        if fut_centre is not None and pd.notna(fut_centre):
            guess = float(fut_centre)
        elif grp["underlying"].notna().any():
            guess = float(grp["underlying"].median())
        else:
            guess = F_guess_underlying
        pairs = _parity_pairs(grp)
        fwd = np.nan
        method = "none"
        if pairs is not None:
            fwd = liquid_parity_forward(*pairs, T, rate, centre=guess)
            if np.isfinite(fwd):
                method = "parity"
        if not np.isfinite(fwd):
            if expiry in fut_by_exp and pd.notna(fut_by_exp[expiry]):
                fwd = float(fut_by_exp[expiry])
                method = "futures"
            else:
                fwd = _interp_futures_forward(futures, T, date)
                if fwd is not None and np.isfinite(fwd):
                    method = "futures_interp"
        if fwd is not None and np.isfinite(fwd):
            forwards[expiry] = fwd
            fwd_method[expiry] = method
            fut = fut_by_exp.get(expiry)
            fut = float(fut) if fut is not None and pd.notna(fut) else None
            fwd_table.append({
                "expiry": expiry,
                "T_days": int(round(T * config.DAYS_PER_YEAR)),
                "forward": float(fwd),
                "method": method,
                "futures_close": fut,
                # same-expiry futures close vs the forward used, in basis points
                "futures_gap_bp": (1e4 * (fut / fwd - 1.0)) if fut and method == "parity" else None,
            })

    opts["forward"] = opts["expiry"].map(forwards)
    drop(~opts["forward"].notna() | ~(opts["forward"] > 0), "no_forward")

    # no-arbitrage bound check and IV
    opts = opts.reset_index(drop=True)
    if len(opts):
        disc = np.exp(-rate * opts["T"].to_numpy())
        K = opts["strike"].to_numpy()
        F = opts["forward"].to_numpy()
        ot = opts["opt_type"].to_numpy()
        lo = np.where(ot == "C", np.maximum(F - K, 0.0), np.maximum(K - F, 0.0)) * disc
        hi = np.where(ot == "C", F, K) * disc
        price = opts["close"].to_numpy()
        tol = 1e-8 * np.maximum(1.0, hi)
        below = price < lo - tol
        above = price > hi + tol
        itm = np.where(ot == "C", K < F, K > F)
        for name, mask in (("below_intrinsic_itm", below & itm),
                           ("below_intrinsic_otm", below & ~itm),
                           ("above_upper_bound", above)):
            if mask.any():
                drops[name] = drops.get(name, 0) + int(mask.sum())
        bad = below | above
        if bad.any():
            opts = opts[~bad].reset_index(drop=True)

    if len(opts):
        vols = np.full(len(opts), np.nan)
        reasons = np.empty(len(opts), dtype=object)
        for ot in ("C", "P"):
            m = (opts["opt_type"] == ot).to_numpy()
            if m.any():
                v, rs = implied_vol_vec(
                    opts["close"].to_numpy()[m], opts["forward"].to_numpy()[m],
                    opts["strike"].to_numpy()[m], opts["T"].to_numpy()[m], rate, ot,
                )
                vols[m] = v
                reasons[m] = rs
        opts["iv"] = vols
        opts["iv_reason"] = reasons
    else:
        opts["iv"] = []
        opts["iv_reason"] = []

    # solver round trip on converged rows
    if len(opts):
        ok = opts["iv_reason"] == REASON_OK
        if ok.any():
            sub = opts[ok]
            rep = black76_price(
                sub["forward"].to_numpy(), sub["strike"].to_numpy(), sub["T"].to_numpy(),
                rate, sub["iv"].to_numpy(), "C",
            )
            rep = np.where(
                (sub["opt_type"] == "C").to_numpy(), rep,
                black76_price(
                    sub["forward"].to_numpy(), sub["strike"].to_numpy(), sub["T"].to_numpy(),
                    rate, sub["iv"].to_numpy(), "P",
                ),
            )
            opts.loc[ok, "reprice_error"] = np.abs(rep - sub["close"].to_numpy())
        else:
            opts["reprice_error"] = np.nan
    else:
        opts["reprice_error"] = []

    return Snapshot(
        date=date, symbol=symbol, n_rows=n_rows, rows=opts, rate=rate,
        forwards=forwards, forward_method=fwd_method, forward_table=fwd_table, drop_reasons=drops,
    )
