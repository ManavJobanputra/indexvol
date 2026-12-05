"""VIX-style index: reproduce the worked example in NSE's India VIX white paper.

The quotes below are the white paper's own hypothetical example (sections 4-6), not market data.
"""

import numpy as np
import pytest

from indexvol.vix import expiry_variance, interpolate_30d

NEAR_K = np.arange(3800, 5601, 100, dtype=float)
NEAR_Q = [0.45, 0.6, 0.78, 0.96, 1.1, 1.23, 1.95, 3.38, 4.48, 7.85, 13.3, 22.58, 40.45,
          76.75, 34.88, 11.53, 3.63, 1.83, 1.18]
NEXT_K = np.arange(4000, 5701, 100, dtype=float)
NEXT_Q = [6.20, 7.83, 10.35, 13.78, 18.38, 23.68, 32.65, 43.00, 61.75, 85.53, 116.50,
          164.15, 120.93, 80.05, 48.30, 30.50, 17.88, 9.45]


def test_near_month_variance_matches_white_paper():
    s1 = expiry_variance(NEAR_K, NEAR_Q, F=5129, K0=5100, T=0.02466, R=0.039)
    assert s1 == pytest.approx(0.072979, abs=2e-5)


def test_next_month_variance_matches_white_paper():
    s2 = expiry_variance(NEXT_K, NEXT_Q, F=5115, K0=5100, T=0.10137, R=0.0465)
    # The paper rounds each of the 18 contributions to 6 decimals before summing (table sum
    # 0.003600): up to 18 * 5e-7 = 9e-6 in the sum, i.e. 9e-6 * 2 / T = 1.8e-4 in variance.
    assert s2 == pytest.approx(0.070942, abs=1.8e-4)


def test_30_day_interpolation_matches_white_paper():
    vix = interpolate_30d(12960 / 525600, 0.072979, 53280 / 525600, 0.070942) * 100
    assert vix == pytest.approx(26.66, abs=0.005)


def test_replica_recovers_a_flat_synthetic_vol():
    """SYNTHETIC: every option priced at 15% vol, futures at the forward. The discrete strip
    (100-point strikes, wings cut where prices fall below 0.05) should give close to 15%."""
    from conftest import make_synthetic_frame

    from indexvol.vix import vix_replica

    df = make_synthetic_frame(expiries=(("2025-11-25", 0.15), ("2025-12-30", 0.15)),
                              strikes=np.arange(18000, 31001, 100), futures_gap_bp=0.0)
    out = vix_replica(df, "2025-11-03", "NIFTY")
    assert (out["near"], out["next"]) == ("2025-11-25", "2025-12-30")
    assert out["vix_replica"] == pytest.approx(0.15, abs=0.002)


def test_replica_rolls_when_near_expiry_is_three_trading_days_away():
    from conftest import make_synthetic_frame

    from indexvol.vix import vix_replica

    df = make_synthetic_frame(expiries=(("2025-11-06", 0.15), ("2025-11-25", 0.15),
                                        ("2025-12-30", 0.15)), futures_gap_bp=0.0)
    out = vix_replica(df, "2025-11-03", "NIFTY")  # 3 trading days to 2025-11-06
    assert (out["near"], out["next"]) == ("2025-11-25", "2025-12-30")
