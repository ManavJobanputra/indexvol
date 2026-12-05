"""Black-76 and Black-Scholes-Merton pricing and Greeks, from first principles."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr


def _d1_d2(F, K, T, sigma):
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_sqrt_t = sigma * np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def _black76_undiscounted(F, K, T, sigma, option_type):
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    d1, d2 = _d1_d2(F, K, T, sigma)
    if option_type == "C":
        return F * ndtr(d1) - K * ndtr(d2)
    if option_type == "P":
        return K * ndtr(-d2) - F * ndtr(-d1)
    raise ValueError(f"option_type must be 'C' or 'P', got {option_type!r}")


def black76_price(F, K, T, r, sigma, option_type):
    """Black-76 price of a European option on a forward, continuous compounding."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    r = np.asarray(r, dtype=float)
    undisc = _black76_undiscounted(F, K, T, sigma, option_type)
    price = np.exp(-r * T) * undisc
    if price.ndim == 0:
        return float(price)
    return price


def bs_price(S, K, T, r, q, sigma, option_type):
    """Black-Scholes-Merton price with continuous dividend yield q."""
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    q = np.asarray(q, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    F = S * np.exp((r - q) * T)
    price = black76_price(F, K, T, r, sigma, option_type)
    return price


def black76_greeks(F, K, T, r, sigma, option_type):
    """Analytic Black-76 Greeks.

    delta = dV/dF (discounted), gamma = d2V/dF2, vega = dV/dsigma per 1.00 of vol,
    theta = dV/dt per YEAR of calendar time with F held fixed (negative for a long
    option as time passes).
    """
    F = float(F)
    K = float(K)
    T = float(T)
    r = float(r)
    sigma = float(sigma)
    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive")
    if option_type not in ("C", "P"):
        raise ValueError(f"option_type must be 'C' or 'P', got {option_type!r}")

    sqrt_t = math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    pdf_d1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    disc = math.exp(-r * T)

    if option_type == "C":
        delta = disc * ndtr(d1)
        value_u = F * ndtr(d1) - K * ndtr(d2)
    else:
        delta = -disc * ndtr(-d1)
        value_u = K * ndtr(-d2) - F * ndtr(-d1)

    gamma = disc * pdf_d1 / (F * sigma * sqrt_t)
    vega = F * disc * pdf_d1 * sqrt_t
    # dV/dT = disc * (F * pdf(d1) * sigma / (2 sqrt(T)) - r * value_u)
    # theta per year of elapsed calendar time = -dV/dT
    theta = disc * (r * value_u - F * pdf_d1 * sigma / (2.0 * sqrt_t))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}


def black76_greeks_arr(F, K, T, r, sigma, is_call):
    """Array version of :func:`black76_greeks` (same units); ``is_call`` is a boolean array."""
    F, K, T, r, sigma = (np.asarray(x, dtype=float) for x in (F, K, T, r, sigma))
    is_call = np.asarray(is_call, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        sqrt_t = np.sqrt(T)
        d1 = (np.log(F / K) + 0.5 * sigma * sigma * T) / (sigma * sqrt_t)
        d2 = d1 - sigma * sqrt_t
        pdf_d1 = np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
        disc = np.exp(-r * T)
        value_u = np.where(is_call, F * ndtr(d1) - K * ndtr(d2), K * ndtr(-d2) - F * ndtr(-d1))
        delta = np.where(is_call, disc * ndtr(d1), -disc * ndtr(-d1))
        gamma = disc * pdf_d1 / (F * sigma * sqrt_t)
        vega = F * disc * pdf_d1 * sqrt_t
        theta = disc * (r * value_u - F * pdf_d1 * sigma / (2.0 * sqrt_t))
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta}
