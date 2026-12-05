"""Surface construction: per-expiry SVI, calendar interpolation of total variance,
and a PCHIP baseline in log-moneyness."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator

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


def fit_expiries(rows, min_strikes: int = 6) -> list[ExpiryFit]:
    """rows: DataFrame with expiry, T, forward, strike, iv, opt_type, vega.

    Uses OTM options only (puts below forward, calls above) already selected upstream.
    """
    fits: list[ExpiryFit] = []
    for expiry, g in rows.groupby("expiry", sort=True):
        g = g[np.isfinite(g["iv"]) & (g["iv"] > 0)]
        if len(g) == 0:
            continue
        # one point per strike: at the money a call and a put can both survive the OTM filter
        g = g.sort_values("strike").drop_duplicates("strike", keep="first")
        T = float(g["T"].iloc[0])
        F = float(g["forward"].iloc[0])
        k = np.log(g["strike"].to_numpy() / F)
        iv = g["iv"].to_numpy()
        vega = g["vega"].to_numpy() if "vega" in g else None
        order = np.argsort(k)
        k, iv = k[order], iv[order]
        if vega is not None:
            vega = vega[order]
        params = None
        pchip = None
        if len(g) >= min_strikes:
            params = fit_svi(k, iv, T, vega=vega)
            if not params.converged:
                params = None
        if len(g) >= 3:
            w = iv * iv * T
            pchip = PchipInterpolator(k, w, extrapolate=False)
        fits.append(
            ExpiryFit(
                expiry=expiry, T=T, forward=F, params=params, ks=k,
                ivs=iv, vegas=vega if vega is not None else np.ones_like(iv),
                pchip=pchip,
            )
        )
    return fits


class Surface:
    """Interpolates per-expiry total variance linearly in T at fixed log-moneyness k."""

    def __init__(self, fits: list[ExpiryFit]):
        self.fits = [f for f in fits if f.params is not None]
        self.fits.sort(key=lambda f: f.T)
        self._Ts = np.array([f.T for f in self.fits])

    @property
    def expiries(self) -> list[ExpiryFit]:
        return self.fits

    def total_variance(self, k, T):
        """Linear-in-T interpolation of w at fixed k, within observed range only."""
        k = np.atleast_1d(np.asarray(k, dtype=float))
        T = np.atleast_1d(np.asarray(T, dtype=float))
        shape = np.broadcast_shapes(k.shape, T.shape)
        if len(self.fits) == 0:
            return np.full(shape, np.nan)
        k, T = np.broadcast_arrays(k, T)
        k_flat = k.ravel()
        T_flat = T.ravel()
        # w per expiry at each point: (nk, nT_expiries)
        w_stack = np.stack([f.params.total_variance(k_flat) for f in self.fits], axis=1)
        ts = self._Ts
        out = np.full(k_flat.shape, np.nan)
        for i in range(k_flat.size):
            tt = T_flat[i]
            w_vals = w_stack[i]
            valid = np.isfinite(w_vals) & np.isfinite(ts)
            if not valid.any():
                continue
            tv = ts[valid]
            wv = w_vals[valid]
            if tt < tv[0] or tt > tv[-1]:
                continue  # no extrapolation in T
            if len(tv) == 1:
                if np.isclose(tt, tv[0]):
                    out[i] = wv[0]
                continue
            out[i] = np.interp(tt, tv, wv)
        return out.reshape(shape)

    def iv(self, k, T):
        w = self.total_variance(k, T)
        return iv_from_total_variance(w, np.asarray(T, dtype=float))

    def k_range(self, T: float) -> tuple[float, float] | None:
        """Interpolated k domain for a given T from bracketing expiries."""
        lower = [f for f in self.fits if f.T <= T]
        upper = [f for f in self.fits if f.T >= T]
        if not lower or not upper:
            return None
        lo_f, hi_f = lower[-1], upper[0]
        return (max(lo_f.ks.min(), hi_f.ks.min()), min(lo_f.ks.max(), hi_f.ks.max()))
