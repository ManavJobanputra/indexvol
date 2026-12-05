"""Tests for cleaning, forward selection and snapshot build.

Uses a small SYNTHETIC bhavcopy-style frame (labelled SYNTHETIC).
"""

import numpy as np
import pandas as pd
import pytest

from indexvol.clean import build_snapshot, option_rows
from indexvol.pricing import black76_price


def _synthetic_frame(F=24500.0, T_days=30, trade="2025-11-03", expiry="2025-12-03"):
    """SYNTHETIC bhavcopy rows with valid put-call parity per strike."""
    r = 0.055
    T = T_days / 365.0
    rows = []
    strikes = [23000, 23500, 24000, 24400, 24500, 24600, 25000, 25500, 26000]
    for K in strikes:
        for ot, code in (("C", "CE"), ("P", "PE")):
            price = black76_price(F, K, T, r, 0.15, ot)
            rows.append(
                {
                    "TradDt": trade, "FinInstrmTp": "IDO", "TckrSymb": "NIFTY",
                    "XpryDt": expiry, "StrkPric": f"{K:.2f}", "OptnTp": code,
                    "ClsPric": f"{price:.2f}", "SttlmPric": f"{price:.2f}",
                    "UndrlygPric": f"{F:.2f}", "OpnIntrst": "100", "TtlTradgVol": "500",
                    "NewBrdLotQty": "75",
                }
            )
    return pd.DataFrame(rows)


def test_option_rows_counts_ido_only():
    df = _synthetic_frame()
    df = pd.concat([df, df.assign(FinInstrmTp="STO", TckrSymb="SOMESTOCK")], ignore_index=True)
    rows = option_rows(df, "NIFTY")
    assert len(rows) == len(_synthetic_frame())


def test_build_snapshot_parity_forward_recovers_F():
    df = _synthetic_frame()
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    assert len(snap.forwards) == 1
    F_est = next(iter(snap.forwards.values()))
    assert F_est == pytest.approx(24500.0, rel=0.01)
    assert snap.forward_method[next(iter(snap.forwards))] == "parity"


def test_build_snapshot_drops_zero_volume():
    df = _synthetic_frame()
    df.loc[0, "TtlTradgVol"] = "0"
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    assert snap.drop_reasons.get("zero_volume", 0) == 1
    assert len(snap.rows) == len(df) - 1


def test_build_snapshot_drops_non_positive_price():
    df = _synthetic_frame()
    df.loc[0, "ClsPric"] = "0"
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    assert snap.drop_reasons.get("non_positive_price", 0) == 1


def test_build_snapshot_drops_expired():
    df = _synthetic_frame(expiry="2025-11-03")
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    assert snap.drop_reasons.get("expired", 0) == len(df)
    assert len(snap.rows) == 0


def test_iv_recovered_on_synthetic():
    df = _synthetic_frame()
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    ok = snap.rows[snap.rows["iv_reason"] == "ok"]
    # ATM-ish rows should recover ~0.15
    atm = ok[(ok["strike"] >= 24000) & (ok["strike"] <= 25000)]
    assert np.allclose(atm["iv"].to_numpy(), 0.15, atol=1e-3)
