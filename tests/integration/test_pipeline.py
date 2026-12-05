"""Integration tests: end-to-end snapshot pipeline on SYNTHETIC data (no network)."""

import numpy as np
import pandas as pd

from indexvol.clean import build_snapshot
from indexvol.metrics import select_otm
from indexvol.pricing import black76_price
from indexvol.surface import Surface, fit_expiries


def _synthetic_snapshot(F=24500.0, trade="2025-11-03", expiry="2025-12-03", days=30):
    """SYNTHETIC rows forming a proper arbitrage-free smile."""
    r = 0.055
    T = days / 365.0
    strikes = np.arange(22000, 27001, 100)
    rows = []
    for K in strikes:
        k = np.log(K / F)
        iv = 0.15 + 0.3 * k * k - 0.1 * k
        for ot, code in (("C", "CE"), ("P", "PE")):
            price = black76_price(F, K, T, r, iv, ot)
            if price <= 0:
                continue
            rows.append(
                {
                    "TradDt": trade, "FinInstrmTp": "IDO", "TckrSymb": "NIFTY",
                    "XpryDt": expiry, "StrkPric": f"{K:.2f}", "OptnTp": code,
                    "ClsPric": f"{price:.4f}", "SttlmPric": f"{price:.4f}",
                    "UndrlygPric": f"{F:.2f}", "OpnIntrst": "100", "TtlTradgVol": "500",
                    "NewBrdLotQty": "75",
                }
            )
    return pd.DataFrame(rows)


def test_end_to_end_surface_fit_recovers_smile():
    df = _synthetic_snapshot()
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    ok = snap.rows[snap.rows["iv_reason"] == "ok"].copy()
    assert len(ok) > 40
    otm = select_otm(ok)
    from indexvol.metrics import vega_column
    otm = otm.assign(vega=vega_column(otm, snap.rate))
    fits = fit_expiries(otm)
    assert len(fits) == 1
    assert fits[0].params is not None and fits[0].params.converged
    # surface ATM close to 0.15 at k=0
    surf = Surface(fits)
    atm = float(np.asarray(surf.iv(0.0, fits[0].T)).ravel()[0])
    assert abs(atm - 0.15) < 0.01


def test_n_iv_converged_le_n_after_filters_le_n_rows():
    df = _synthetic_snapshot()
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    n_conv = int((snap.rows["iv_reason"] == "ok").sum())
    assert n_conv <= len(snap.rows) <= snap.n_rows
