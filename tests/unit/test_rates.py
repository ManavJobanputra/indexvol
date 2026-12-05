"""Dated rate schedule and explicit rate passing (F2, F13). SYNTHETIC frames only."""

import numpy as np
import pytest

from indexvol import config
from indexvol.clean import build_snapshot
from indexvol.sensitivity import atm_iv_at_rate


@pytest.mark.parametrize(
    "date,rate",
    [
        ("2025-06-06", 0.055), ("2025-11-28", 0.055), ("2025-12-04", 0.055),
        ("2025-12-05", 0.0525), ("2026-10-06", 0.0525), ("2026-10-07", 0.055),
        ("2026-12-03", 0.055), ("2026-12-04", 0.06), ("2027-03-01", 0.06),
    ],
)
def test_rate_schedule_by_trade_date(date, rate):
    assert config.rate_for(date) == pytest.approx(rate)


def test_rate_before_schedule_raises():
    with pytest.raises(ValueError):
        config.rate_for("2024-01-01")


def test_no_global_mutable_rate():
    assert not hasattr(config, "RATE")


def test_build_snapshot_uses_schedule_rate_by_default(synthetic_frame):
    # SYNTHETIC prices generated at the 5.25% in force on 2025-12-10
    df = synthetic_frame(trade="2025-12-10", expiries=(("2026-01-09", 0.15),), r=0.0525)
    snap = build_snapshot(df, "NIFTY", "2025-12-10")
    assert snap.rate == pytest.approx(0.0525)
    F = next(iter(snap.forwards.values()))
    assert F == pytest.approx(24500.0, abs=0.05)


def test_build_snapshot_explicit_rate_changes_forward(synthetic_frame):
    df = synthetic_frame(F=24537.5)  # off-strike, so C - P != 0 at the middle strike
    f_lo = next(iter(build_snapshot(df, "NIFTY", "2025-11-03", rate=0.045).forwards.values()))
    f_hi = next(iter(build_snapshot(df, "NIFTY", "2025-11-03", rate=0.065).forwards.values()))
    # Each pair gives K + (F - K) e^{(r - 0.055)T} for SYNTHETIC prices made at 5.5%: the rate
    # moves the estimate by (F - K)(e^{0.01 T} - e^{-0.01 T}), a small fraction of a point
    # here, up or down depending on which side of F the median pair sits.
    assert 0 < abs(f_hi - f_lo) < 1.0


def test_sensitivity_passes_rate_without_mutating_config(synthetic_frame):
    df = synthetic_frame(expiries=(("2025-11-20", 0.15), ("2025-12-20", 0.16)))
    before = dict(vars(config))
    base = atm_iv_at_rate(df, "NIFTY", "2025-11-03", 0.055)
    up = atm_iv_at_rate(df, "NIFTY", "2025-11-03", 0.065)
    assert base is not None and up is not None and np.isfinite(base) and np.isfinite(up)
    assert {k: v for k, v in vars(config).items() if not k.startswith("__")} == {
        k: v for k, v in before.items() if not k.startswith("__")
    }
