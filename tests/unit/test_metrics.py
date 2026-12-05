"""Metric pipeline behaviour (F5 scoring, F7, F12, F14). SYNTHETIC frames only."""

import numpy as np
import pytest
from conftest import make_synthetic_frame, write_bhavcopy_zip

from indexvol.clean import build_snapshot
from indexvol.greeks import contract_greeks
from indexvol.metrics import holdout_errors, run_all, select_otm, snapshot_result
from indexvol.pricing import black76_greeks


def _smile(k, atm):
    return atm + 0.3 * k * k - 0.1 * k


def test_forward_table_reports_futures_gap_in_bp(tmp_path):
    df = make_synthetic_frame(futures_gap_bp=5.0, smile=_smile)
    m, _ = snapshot_result(df, "NIFTY", "2025-11-03", tmp_path)
    (row,) = m["forwards"]
    assert row["method"] == "parity"
    assert row["futures_gap_bp"] == pytest.approx(5.0, abs=0.1)
    assert row["T_days"] == 30


def test_run_all_records_failures_instead_of_skipping(tmp_path):
    good = make_synthetic_frame(smile=_smile)
    write_bhavcopy_zip(good, tmp_path / "BhavCopy_NSE_FO_0_0_0_20251103_F_0000.csv.zip")
    (tmp_path / "BhavCopy_NSE_FO_0_0_0_20251104_F_0000.csv.zip").write_bytes(b"not a zip")
    data, _ = run_all(tmp_path)
    assert [s["date"] for s in data["snapshots"]] == ["2025-11-03"]
    read_failures = [f for f in data["failures"] if f["stage"] == "read"]
    assert [f["date"] for f in read_failures] == ["2025-11-04"]
    assert "zip" in read_failures[0]["error"].lower()
    # the SYNTHETIC file has no BANKNIFTY rows: that is recorded too, not skipped
    assert {"date": "2025-11-03", "symbol": "BANKNIFTY"}.items() <= next(
        f for f in data["failures"] if f["stage"] == "snapshot").items()


def test_run_all_respects_date_window(tmp_path):
    for d in ("20251103", "20251104"):
        df = make_synthetic_frame(trade=f"{d[:4]}-{d[4:6]}-{d[6:]}", smile=_smile)
        write_bhavcopy_zip(df, tmp_path / f"BhavCopy_NSE_FO_0_0_0_{d}_F_0000.csv.zip")
    data, _ = run_all(tmp_path, start="2025-11-04", end="2025-11-04")
    assert {s["date"] for s in data["snapshots"]} == {"2025-11-04"}


def test_holdout_scores_every_model_on_the_same_points():
    df = make_synthetic_frame(smile=_smile, expiries=(("2025-11-20", 0.15), ("2025-12-03", 0.16)))
    snap = build_snapshot(df, "NIFTY", "2025-11-03")
    otm = select_otm(snap.rows[snap.rows["iv_reason"] == "ok"])
    h = holdout_errors(otm, snap.rate)
    sizes = {name: len(v["rel"]) for name, v in h.items()}
    assert len(set(sizes.values())) == 1 and next(iter(sizes.values())) > 10
    for v in h.values():
        assert np.all(np.isfinite(v["rel"]))


def test_contract_greeks_use_given_rate_and_display_units():
    df = make_synthetic_frame(smile=_smile)
    snap = build_snapshot(df, "NIFTY", "2025-11-03", rate=0.0525)
    rows = snap.rows[snap.rows["iv_reason"] == "ok"].head(5)
    out = contract_greeks(rows, 0.0525)
    r0 = rows.iloc[0]
    ref = black76_greeks(r0["forward"], r0["strike"], r0["T"], 0.0525, r0["iv"], r0["opt_type"])
    assert out.iloc[0]["delta"] == pytest.approx(ref["delta"])
    assert out.iloc[0]["vega_per_volpt"] == pytest.approx(ref["vega"] / 100)
    assert out.iloc[0]["theta_per_day"] == pytest.approx(ref["theta"] / 365)


def test_parallel_run_matches_serial_exactly(tmp_path):
    for d in ("20251103", "20251104", "20251105"):
        df = make_synthetic_frame(trade=f"{d[:4]}-{d[4:6]}-{d[6:]}", smile=_smile,
                                  expiries=(("2025-11-20", 0.15), ("2025-12-03", 0.16)))
        write_bhavcopy_zip(df, tmp_path / f"BhavCopy_NSE_FO_0_0_0_{d}_F_0000.csv.zip")
    serial, _ = run_all(tmp_path, processes=1)
    parallel, _ = run_all(tmp_path, processes=2)
    assert serial == parallel


def test_thin_expiries_are_flagged_and_reported_separately(tmp_path):
    """SYNTHETIC: one expiry trades 500 lots per strike, the other 2; the thin one is flagged and
    the liquid-only holdout excludes its points."""
    df = make_synthetic_frame(smile=_smile, expiries=(("2025-11-20", 0.15), ("2025-12-03", 0.16)))
    df.loc[df["XpryDt"] == "2025-12-03", "TtlTradgVol"] = "2"
    m, ex = snapshot_result(df, "NIFTY", "2025-11-03", tmp_path)
    assert m["fits"]["n_thin"] == 1
    thin = {f.expiry: f.thin for f in ex["fits"]}
    assert thin == {"2025-11-20": False, "2025-12-03": True}
    h = ex["holdout_errors"]["svi"]
    assert h["thin"].any() and (~h["thin"]).any()
    assert m["holdout_liquid"]["svi"]["n"] == int((~h["thin"]).sum())
