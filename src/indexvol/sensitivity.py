"""Rate sensitivity: how the 30-day ATM implied vol moves when the assumed rate moves.

The rate is an assumption (see ``config.RATE_SCHEDULE``). For a few snapshots we rebuild forwards,
IVs and the surface at ``rate`` and ``rate +/- 100 bp`` and report the shift. The rate is passed
down as an argument; no module state is changed.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from . import config
from .clean import build_snapshot
from .data import bhavcopy_path, read_bhavcopy
from .metrics import select_otm, vega_column
from .surface import Surface, fit_expiries

SHIFT = 0.01


def atm_iv_at_rate(df, symbol: str, date: str, rate: float, **fit_kwargs):
    """30-day ATM implied vol (decimal) with every step run at ``rate``; None if unavailable."""
    snap = build_snapshot(df, symbol, date, rate=rate)
    conv = snap.rows[snap.rows["iv_reason"] == "ok"]
    otm = select_otm(conv)
    if otm.empty:
        return None
    otm = otm.assign(vega=vega_column(otm, rate))
    surf = Surface(fit_expiries(otm, **fit_kwargs))
    if not surf.fits:
        return None
    v = float(np.asarray(surf.iv(0.0, 30.0 / config.DAYS_PER_YEAR)).ravel()[0])
    return v if np.isfinite(v) else None


def rate_sensitivity(raw_dir: Path, sample_dates: list[str], symbol: str, **fit_kwargs) -> dict:
    out = {"dates": [], "base": [], "minus": [], "plus": []}
    for date in sample_dates:
        df = read_bhavcopy(bhavcopy_path(raw_dir, dt.date.fromisoformat(date)))
        r = config.rate_for(date)
        vals = [atm_iv_at_rate(df, symbol, date, x, **fit_kwargs)
                for x in (r, r - SHIFT, r + SHIFT)]
        if all(v is not None for v in vals):
            out["dates"].append(date)
            out["base"].append(vals[0])
            out["minus"].append(vals[1])
            out["plus"].append(vals[2])
    if not out["base"]:
        return {"symbol": symbol, "n": 0, "dates": [], "note": "no 30-day ATM IV on sampled dates"}
    base, lo, hi = (np.array(out[k]) for k in ("base", "minus", "plus"))
    return {
        "symbol": symbol,
        "n": len(base),
        "dates": out["dates"],
        "atm_iv_30d_base": float(np.median(base)),
        "shift_volpts_minus_100bp": float(np.median(lo - base) * 100),
        "shift_volpts_plus_100bp": float(np.median(hi - base) * 100),
    }
