"""Rate sensitivity: how forwards and 30-day ATM IV move at +/-100 bp.

Rate is an assumption (see config.py). This module recomputes the ATM implied vol at
30 days for a small set of snapshots under rate +/- 0.01 and reports the shift.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config
from .clean import build_snapshot
from .metrics import _vega_column, select_otm
from .surface import Surface, fit_expiries


def atm_iv_at_rate(df, symbol: str, date: str, rate: float):
    """Return 30-day ATM IV (decimal) at a given rate, or None."""
    # Temporarily override the module rate used inside clean.build_snapshot via monkeypatch-free
    # recompute: build_snapshot reads config.RATE, so we replicate its use by patching locally.
    original = config.RATE
    try:
        config.RATE = rate
        snap = build_snapshot(df, symbol, date)
    finally:
        config.RATE = original
    rows = snap.rows
    conv = rows[rows["iv_reason"] == "ok"].copy()
    if conv.empty:
        return None
    otm = select_otm(conv)
    if otm.empty:
        return None
    otm = otm.assign(vega=_vega_column(otm))
    fits = fit_expiries(otm)
    surf = Surface(fits)
    if not surf.fits:
        return None
    val = surf.iv(0.0, 30.0 / config.DAYS_PER_YEAR)
    v = float(np.asarray(val).ravel()[0])
    return v if np.isfinite(v) else None


def rate_sensitivity(raw_dir: Path, sample_dates: list[str], symbol: str) -> dict:
    from .data import read_bhavcopy

    out = {"base": [], "minus_100bp": [], "plus_100bp": []}
    for date in sample_dates:
        path = raw_dir / f"BhavCopy_NSE_FO_0_0_0_{date.replace('-', '')}_F_0000.csv.zip"
        if not path.is_file():
            continue
        df = read_bhavcopy(path)
        base = atm_iv_at_rate(df, symbol, date, config.RATE)
        lo = atm_iv_at_rate(df, symbol, date, config.RATE - 0.01)
        hi = atm_iv_at_rate(df, symbol, date, config.RATE + 0.01)
        if base is not None and lo is not None and hi is not None:
            out["base"].append(base)
            out["minus_100bp"].append(lo)
            out["plus_100bp"].append(hi)
    if not out["base"]:
        return {}
    base = np.array(out["base"])
    lo = np.array(out["minus_100bp"])
    hi = np.array(out["plus_100bp"])
    return {
        "symbol": symbol,
        "n": len(base),
        "atm_iv_30d_base": float(np.median(base)),
        "atm_iv_30d_minus_100bp": float(np.median(lo)),
        "atm_iv_30d_plus_100bp": float(np.median(hi)),
        "shift_volpts_minus_100bp": float(np.median(lo - base) * 100),
        "shift_volpts_plus_100bp": float(np.median(hi - base) * 100),
    }
