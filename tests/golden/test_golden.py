"""Reference tests. Values were computed by numerical integration of the payoff and by finite
differences, independently of any closed-form implementation. Do not edit."""

import math

import numpy as np
import pytest

from indexvol.forward import parity_forward
from indexvol.iv import implied_vol
from indexvol.pricing import black76_greeks, black76_price, bs_price

# F, K, T, r, sigma, type, price
PRICES = [
    (24500, 24500, 30 / 365, 0.065, 0.14, "C", 390.1836141164),
    (24500, 23500, 30 / 365, 0.065, 0.17, "P", 126.7423978893),
    (24500, 25500, 7 / 365, 0.065, 0.12, "C", 1.1039055814),
    (52000, 50000, 60 / 365, 0.065, 0.18, "P", 686.3836845982),
    (52000, 54000, 180 / 365, 0.065, 0.20, "C", 2008.0966970046),
    (20, 20, 4 / 12, 0.09, 0.25, "P", 1.1166414566),
]


@pytest.mark.parametrize("F,K,T,r,sigma,ot,expected", PRICES)
def test_black76_price(F, K, T, r, sigma, ot, expected):
    assert black76_price(F, K, T, r, sigma, ot) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("F,K,T,r,sigma,ot,price", PRICES)
def test_implied_vol_recovers_sigma(F, K, T, r, sigma, ot, price):
    assert implied_vol(price, F, K, T, r, ot) == pytest.approx(sigma, abs=1e-6)


@pytest.mark.parametrize("ot,expected", [("C", 4.759422392871538), ("P", 0.8085993729000932)])
def test_black_scholes_textbook(ot, expected):
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, ot) == pytest.approx(expected, rel=1e-8)


def test_black_scholes_with_dividend_yield_matches_forward_form():
    S, K, T, r, q, s = 24400, 24600, 0.25, 0.065, 0.012, 0.15
    F = S * math.exp((r - q) * T)
    for ot in "CP":
        assert bs_price(S, K, T, r, q, s, ot) == pytest.approx(
            black76_price(F, K, T, r, s, ot), rel=1e-10
        )


@pytest.mark.parametrize(
    "ot,delta,theta", [("C", 0.415542763, -2003.51521), ("P", -0.576475563, -1984.17086)]
)
def test_greeks(ot, delta, theta):
    g = black76_greeks(24500, 24800, 45 / 365, 0.065, 0.15, ot)
    assert g["delta"] == pytest.approx(delta, rel=1e-5)
    assert g["gamma"] == pytest.approx(0.000300332, rel=1e-4)
    assert g["vega"] == pytest.approx(3333.9022, rel=1e-5)
    assert g["theta"] == pytest.approx(theta, rel=1e-4)


def test_round_trip_grid_otm():
    F, r = 24500.0, 0.065
    checked = 0
    for T in (2 / 365, 7 / 365, 30 / 365, 90 / 365, 1.0):
        for m in (0.85, 0.92, 0.97, 1.0, 1.03, 1.08, 1.15):
            for sigma in (0.08, 0.15, 0.30, 0.80):
                K = F * m
                ot = "P" if K < F else "C"
                price = black76_price(F, K, T, r, sigma, ot)
                if price < 1e-4:
                    continue  # volatility is not identifiable from a near-zero price
                assert implied_vol(price, F, K, T, r, ot) == pytest.approx(sigma, abs=1e-6)
                checked += 1
    assert checked > 90


@pytest.mark.parametrize(
    "price,F,K,T,ot",
    [
        (400.0, 24500, 24000, 0.1, "C"),  # below discounted intrinsic
        (25000.0, 24500, 24500, 0.1, "C"),  # above discounted forward
        (24600.0, 24500, 24500, 0.1, "P"),  # above discounted strike
        (-1.0, 24500, 24500, 0.1, "C"),
        (100.0, 24500, 24500, 0.0, "C"),  # expired
    ],
)
def test_no_solution_is_nan(price, F, K, T, ot):
    assert math.isnan(implied_vol(price, F, K, T, 0.065, ot))


def test_parity_forward_is_robust_to_one_bad_pair():
    F, T, r = 24537.5, 20 / 365, 0.065
    strikes = np.array([24400, 24450, 24500, 24550, 24600], dtype=float)
    calls = np.array([black76_price(F, k, T, r, 0.14, "C") for k in strikes])
    puts = np.array([black76_price(F, k, T, r, 0.14, "P") for k in strikes])
    calls[0] += 75.0  # stale print
    puts[1] = np.nan
    assert parity_forward(strikes, calls, puts, T, r) == pytest.approx(F, abs=1e-6)
