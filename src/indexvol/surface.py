"""Surface construction: per-expiry smiles, linear-in-T total variance, no extrapolation.

Per expiry we fit a smile in total variance ``w(k) = sigma^2 T`` against log-moneyness
``k = ln(K/F)`` from out-of-the-money options. Expiries are fitted in order of maturity so that the
constrained SVI can be held above the previous expiry (calendar penalty). A PCHIP interpolant of
the observed ``w`` is kept per expiry as a model-free baseline.

``Surface`` interpolates ``w`` linearly in ``T`` at fixed ``k``. It returns NaN outside what the
data supports: before the first or after the last fitted expiry, and outside the k range observed
on *both* bracketing expiries (on an expiry itself, outside that expiry's observed range).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from . import config
from .svi import SVIParams, fit_svi, iv_from_total_variance


@dataclass
class ExpiryFit:
    expiry: str
    T: float
    forward: float
    params: SVIParams | None
    ks: np.ndarray
    ivs: np.ndarray
    vegas: np.ndarray
    pchip: PchipInterpolator | None
    status: str = "ok"
    median_volume: float = float("nan")

    @property
    def thin(self) -> bool:
        return bool(self.median_volume < config.THIN_MEDIAN_VOLUME)


def one_point_per_strike(g: pd.DataFrame) -> pd.DataFrame:
    """OTM rows with one row per strike. Only K == F exactly can carry both a call and a put
    (both count as OTM there); keep the call so the choice is explicit and stable."""
    g = g.sort_values(["strike", "opt_type"], kind="mergesort")  # "C" sorts before "P"
    return g.drop_duplicates("strike", keep="first")


def fit_expiries(rows: pd.DataFrame, constrained: bool = True, calendar: bool = True,
                 min_strikes: int | None = None, **fit_kwargs) -> list[ExpiryFit]:
    """rows: OTM DataFrame with expiry, T, forward, strike, iv, opt_type and (optionally) vega."""
    min_strikes = config.MIN_STRIKES_FOR_SVI if min_strikes is None else min_strikes
    groups = []
    for expiry, g in rows.groupby("expiry", sort=True):
        g = one_point_per_strike(g[np.isfinite(g["iv"]) & (g["iv"] > 0)])
        if len(g):
            groups.append((float(g["T"].iloc[0]), expiry, g))
    groups.sort(key=lambda x: x[0])

    fits: list[ExpiryFit] = []
    earlier: list[ExpiryFit] = []
    for T, expiry, g in groups:
        F = float(g["forward"].iloc[0])
        k = np.log(g["strike"].to_numpy() / F)
        iv = g["iv"].to_numpy()
        vega = g["vega"].to_numpy() if "vega" in g else None
        params, status = None, "too_few_points"
        if len(g) >= min_strikes:
            floor = None
            if constrained and calendar and earlier:
                # every earlier fitted expiry, not only the previous one: two expiries can cross
                # at a k that the expiries in between do not observe
                floor = [(e.params, float(e.ks.min()), float(e.ks.max())) for e in earlier]
            params = fit_svi(k, iv, T, vega=vega, constrained=constrained,
                             calendar_floor=floor, **fit_kwargs)
            status = params.status
            if not params.converged:
                params = None
        pchip = PchipInterpolator(k, iv * iv * T, extrapolate=False) if len(g) >= 3 else None
        fit = ExpiryFit(expiry=expiry, T=T, forward=F, params=params, ks=k, ivs=iv,
                        vegas=vega if vega is not None else np.ones_like(iv), pchip=pchip,
                        status=status,
                        median_volume=float(g["volume"].median()) if "volume" in g else np.nan)
        fits.append(fit)
        if params is not None:
            earlier.append(fit)
    return fits


class Surface:
    """Linear-in-T interpolation of per-expiry total variance at fixed k, no extrapolation."""

    def __init__(self, fits: list[ExpiryFit]):
        self.fits = sorted([f for f in fits if f.params is not None], key=lambda f: f.T)
        self._Ts = np.array([f.T for f in self.fits])
        self._klo = np.array([f.ks.min() for f in self.fits])
        self._khi = np.array([f.ks.max() for f in self.fits])

    @property
    def expiries(self) -> list[ExpiryFit]:
        return self.fits

    def k_domain(self, T):
        """(k_lo, k_hi) supported at maturity T, NaN where T is outside the fitted expiries."""
        T = np.asarray(T, dtype=float)
        lo, hi = np.full(T.shape, np.nan), np.full(T.shape, np.nan)
        if not self.fits:
            return lo, hi
        ts = self._Ts
        j = np.clip(np.searchsorted(ts, T, side="left"), 0, len(ts) - 1)
        exact = np.isclose(ts[j], T, rtol=0, atol=1e-12)
        inside = (T > ts[0]) & (T < ts[-1])
        i_lo = np.clip(j - 1, 0, len(ts) - 1)
        between = inside & ~exact
        lo = np.where(exact, self._klo[j], lo)
        hi = np.where(exact, self._khi[j], hi)
        lo = np.where(between, np.maximum(self._klo[i_lo], self._klo[j]), lo)
        hi = np.where(between, np.minimum(self._khi[i_lo], self._khi[j]), hi)
        return lo, hi

    def total_variance(self, k, T):
        k = np.asarray(k, dtype=float)
        T = np.asarray(T, dtype=float)
        k, T = np.broadcast_arrays(np.atleast_1d(k), np.atleast_1d(T))
        out = np.full(k.shape, np.nan)
        if not self.fits:
            return out
        ts = self._Ts
        k_lo, k_hi = self.k_domain(T)
        ok = np.isfinite(k_lo) & (k >= k_lo - 1e-12) & (k <= k_hi + 1e-12)
        if not ok.any():
            return out
        kk, tt = k[ok], T[ok]
        j = np.clip(np.searchsorted(ts, tt, side="left"), 0, len(ts) - 1)
        exact = np.isclose(ts[j], tt, rtol=0, atol=1e-12)
        i0 = np.where(exact, j, np.clip(j - 1, 0, len(ts) - 1))
        i1 = j
        w_all = np.stack([f.params.total_variance(kk) for f in self.fits])  # (n_exp, n_pts)
        cols = np.arange(kk.size)
        w0, w1 = w_all[i0, cols], w_all[i1, cols]
        span = ts[i1] - ts[i0]
        frac = np.where(span > 0, (tt - ts[i0]) / np.where(span > 0, span, 1.0), 0.0)
        out[ok] = w0 + frac * (w1 - w0)
        return out

    def iv(self, k, T):
        w = self.total_variance(k, T)
        return iv_from_total_variance(w, np.broadcast_to(np.asarray(T, dtype=float), w.shape))


# --- model registry ------------------------------------------------------------------------------
# Each smile model is a name -> fitting recipe. "svi_*" are per-expiry constrained SVI fits with
# different residual weightings, "raw_svi" the original unconstrained fit, "ssvi_*" one joint SSVI
# surface. PCHIP is not a surface model here: every ExpiryFit carries its own PCHIP baseline.
MODELS = {
    "raw_svi": {"kind": "svi", "constrained": False, "weighting": "vega"},
    "svi_vega": {"kind": "svi", "constrained": True, "weighting": "vega"},
    "svi_none": {"kind": "svi", "constrained": True, "weighting": "none"},
    "svi_iv": {"kind": "svi", "constrained": True, "weighting": "iv"},
    "ssvi_vega": {"kind": "ssvi", "weighting": "vega"},
    "ssvi_none": {"kind": "ssvi", "weighting": "none"},
    "ssvi_iv": {"kind": "ssvi", "weighting": "iv"},
}


def fit_model(rows: pd.DataFrame, model: str | None = None, **fit_kwargs) -> list[ExpiryFit]:
    """Fit the named model (default ``config.SURFACE_MODEL``) to OTM rows of one snapshot."""
    model = model or config.SURFACE_MODEL
    spec = MODELS[model]
    if spec["kind"] == "svi":
        return fit_expiries(rows, constrained=spec["constrained"], weighting=spec["weighting"],
                            **fit_kwargs)
    return _fit_ssvi_expiries(rows, spec["weighting"], **fit_kwargs)


def _fit_ssvi_expiries(rows, weighting, min_strikes=None, **fit_kwargs) -> list[ExpiryFit]:
    from .ssvi import fit_ssvi

    # same expiries, points and PCHIP baselines as the SVI path; only the smiles differ
    base = fit_expiries(rows, constrained=True, calendar=False, min_strikes=10**9)
    min_strikes = config.MIN_STRIKES_FOR_SVI if min_strikes is None else min_strikes
    eligible = [f for f in base if len(f.ks) >= min_strikes]
    for f in base:
        f.status = "too_few_points" if len(f.ks) < min_strikes else "ok"
    if not eligible:
        return base
    fit = fit_ssvi([(f.T, f.ks, f.ivs, f.vegas) for f in eligible], weighting=weighting,
                   **{k: v for k, v in fit_kwargs.items() if k in ("seed", "n_starts")})
    if fit is None:
        for f in eligible:
            f.status = "optimiser_failed"
        return base
    for f, sl in zip(sorted(eligible, key=lambda f: f.T), fit.slices(), strict=True):
        sl.n_points = len(f.ks)
        f.params = sl
    return base
