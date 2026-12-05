"""Unit tests for pricing, Greeks, IV and forward."""

import math

import numpy as np
import pytest

from indexvol.forward import parity_forward
from indexvol.iv import implied_vol, implied_vol_vec
from indexvol.pricing import black76_greeks, black76_price, bs_price


def test_put_call_parity_black76():
    F, K, T, r, sigma = 24500.0, 24300.0, 45 / 365, 0.055, 0.16
    c = black76_price(F, K, T, r, sigma, "C")
    p = black76_price(F, K, T, r, sigma, "P")
    assert c - p == pytest.approx(math.exp(-r * T) * (F - K), rel=1e-12, abs=1e-10)


def test_put_call_parity_bsm():
    S, K, T, r, q, sigma = 24500.0, 25000.0, 0.3, 0.055, 0.01, 0.15
    c = bs_price(S, K, T, r, q, sigma, "C")
    p = bs_price(S, K, T, r, q, sigma, "P")
    assert c - p == pytest.approx(S * math.exp(-q * T) - K * math.exp(-r * T), rel=1e-10)


def test_greeks_match_finite_differences():
    F, K, T, r, sigma = 24500.0, 24800.0, 45 / 365, 0.055, 0.15
    g = black76_greeks(F, K, T, r, sigma, "C")
    h = 1e-2
    base = black76_price(F, K, T, r, sigma, "C")
    up = black76_price(F + h, K, T, r, sigma, "C")
    dn = black76_price(F - h, K, T, r, sigma, "C")
    assert g["delta"] == pytest.approx((up - dn) / (2 * h), rel=1e-4)
    assert g["gamma"] == pytest.approx((up - 2 * base + dn) / (h * h), rel=1e-3)
    dv = 1e-5
    v_up = black76_price(F, K, T, r, sigma + dv, "C")
    v_dn = black76_price(F, K, T, r, sigma - dv, "C")
    assert g["vega"] == pytest.approx((v_up - v_dn) / (2 * dv), rel=1e-4)
    dt = 1e-5
    t_up = black76_price(F, K, T + dt, r, sigma, "C")
    t_dn = black76_price(F, K, T - dt, r, sigma, "C")
    # theta = -dV/dT
    assert g["theta"] == pytest.approx(-(t_up - t_dn) / (2 * dt), rel=1e-3)


def test_iv_monotone_in_price():
    F, K, T, r = 24500.0, 24500.0, 30 / 365, 0.055
    vols = [
        implied_vol(black76_price(F, K, T, r, s, "C"), F, K, T, r, "C")
        for s in (0.1, 0.15, 0.2, 0.3)
    ]
    assert all(a < b for a, b in zip(vols, vols[1:], strict=False))


def test_iv_roundtrip_random():
    rng = np.random.default_rng(0)
    for _ in range(200):
        F = rng.uniform(100, 60000)
        K = F * rng.uniform(0.7, 1.3)
        T = rng.uniform(2 / 365, 2.0)
        sigma = rng.uniform(0.05, 1.0)
        ot = "C" if K >= F else "P"
        price = black76_price(F, K, T, 0.055, sigma, ot)
        if price < 1e-3:
            continue
        iv = implied_vol(price, F, K, T, 0.055, ot)
        assert iv == pytest.approx(sigma, abs=1e-5)


def test_iv_vec_reason_codes():
    F = np.array([24500.0, 24500.0, 24500.0, 24500.0])
    K = np.array([24000.0, 24500.0, 24500.0, 24500.0])
    T = np.array([0.1, 0.1, 0.1, 0.0])
    prices = np.array([400.0, 25000.0, 100.0, 100.0])
    vol, reason = implied_vol_vec(prices, F, K, T, 0.055, "C")
    assert reason[0] == "below_intrinsic"
    assert reason[1] == "above_bound"
    assert reason[2] == "ok"
    assert reason[3] == "expired"


def test_parity_forward_basic():
    F, T, r = 24500.0, 0.1, 0.055
    strikes = np.array([24000, 24500, 25000], dtype=float)
    calls = np.array([black76_price(F, k, T, r, 0.2, "C") for k in strikes])
    puts = np.array([black76_price(F, k, T, r, 0.2, "P") for k in strikes])
    assert parity_forward(strikes, calls, puts, T, r) == pytest.approx(F, abs=1e-6)


def test_parity_forward_all_nan():
    assert math.isnan(parity_forward([1, 2], [np.nan, np.nan], [np.nan, np.nan], 0.1, 0.05))
