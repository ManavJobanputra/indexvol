"""SSVI: one joint, arbitrage-aware surface (Gatheral & Jacquier, power-law phi).

    w(k, theta) = theta/2 * (1 + rho*phi*k + sqrt((phi*k + rho)^2 + 1 - rho^2))
    phi(theta)  = eta / (theta^gamma * (1 + theta)^(1 - gamma))

Three global parameters (rho, eta, gamma) and one ATM total variance theta_i per expiry. The
parameterisation enforces eta(1+|rho|) <= 2, 0 < gamma <= 1/2 and theta strictly increasing in T.
These are the conditions under which Gatheral & Jacquier state the surface is free of static
arbitrage; we do not rely on that statement and run the same numerical g(k) and calendar checks as
for SVI.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares


@dataclass
class SSVISlice:
    """One expiry of an SSVI surface; duck-types :class:`indexvol.svi.SVIParams`."""

    theta: float
    rho: float
    phi: float
    converged: bool = True
    n_points: int = 0
    status: str = "ok"
    on_bound: tuple[str, ...] = field(default_factory=tuple)

    def total_variance(self, k):
        k = np.asarray(k, dtype=float)
        z = self.phi * k + self.rho
        return 0.5 * self.theta * (1 + self.rho * self.phi * k
                                   + np.sqrt(z * z + 1 - self.rho ** 2))

    def derivatives(self, k):
        k = np.asarray(k, dtype=float)
        z = self.phi * k + self.rho
        R = np.sqrt(z * z + 1 - self.rho ** 2)
        w = 0.5 * self.theta * (1 + self.rho * self.phi * k + R)
        w1 = 0.5 * self.theta * self.phi * (self.rho + z / R)
        w2 = 0.5 * self.theta * self.phi ** 2 * (1 - self.rho ** 2) / R ** 3
        return w, w1, w2

    @property
    def wing_slope(self) -> float:
        return float(0.5 * self.theta * self.phi * (1 + abs(self.rho)))


def _phi(theta, eta, gamma):
    return eta / (theta ** gamma * (1 + theta) ** (1 - gamma))


def _unpack(x, n):
    rho, c, gamma = x[0], x[1], x[2]
    eta = 2.0 * c / (1.0 + abs(rho))
    thetas = np.cumsum(np.exp(x[3:3 + n]))
    return rho, eta, gamma, thetas


@dataclass
class SSVIFit:
    rho: float
    eta: float
    gamma: float
    thetas: np.ndarray
    Ts: np.ndarray
    on_bound: tuple[str, ...]

    def slices(self) -> list[SSVISlice]:
        """One slice per expiry. The parameters are shared, so a bound hit is reported once, on
        the first slice, and counts as one fit on a bound per surface."""
        return [SSVISlice(theta=float(t), rho=self.rho, phi=float(_phi(t, self.eta, self.gamma)),
                          on_bound=self.on_bound if i == 0 else ())
                for i, t in enumerate(self.thetas)]


def fit_ssvi(data, weighting: str = "vega", seed: int = 12345, n_starts: int = 4,
             tol: float = 1e-10, max_nfev: int = 2000) -> SSVIFit | None:
    """Fit SSVI jointly. ``data`` is a list of (T, k, iv, vega) per expiry, sorted by T."""
    data = sorted(data, key=lambda d: d[0])
    n = len(data)
    if n == 0:
        return None
    Ts = np.array([d[0] for d in data])
    ks = [np.asarray(d[1], float) for d in data]
    ivs = [np.asarray(d[2], float) for d in data]
    w_t = [iv * iv * T for iv, T in zip(ivs, Ts, strict=True)]
    if weighting == "vega":
        sws = []
        for d in data:
            v = np.maximum(np.asarray(d[3], float), 0.0)
            sws.append(np.sqrt(np.maximum(v / v.max(), 1e-6)) if v.max() > 0 else np.ones_like(v))
    else:
        sws = [np.ones_like(k) for k in ks]
    scales = [float(np.median(w)) for w in w_t]

    def resid(x):
        rho, eta, gamma, thetas = _unpack(x, n)
        out = []
        for i in range(n):
            phi = _phi(thetas[i], eta, gamma)
            z = phi * ks[i] + rho
            w = 0.5 * thetas[i] * (1 + rho * phi * ks[i] + np.sqrt(z * z + 1 - rho * rho))
            if weighting == "iv":
                out.append((np.sqrt(np.maximum(w, 0) / Ts[i]) - ivs[i]) / 0.01)
            else:
                out.append(sws[i] * (w - w_t[i]) / scales[i])
        return np.concatenate(out)

    # ATM total variance guess per expiry, made strictly increasing
    atm = np.array([float(np.interp(0.0, k[np.argsort(k)], w[np.argsort(k)]))
                    for k, w in zip(ks, w_t, strict=True)])
    atm = np.maximum.accumulate(np.maximum(atm, 1e-6))
    inc = np.diff(np.concatenate([[0.0], atm]))
    inc = np.maximum(inc, 1e-3 * atm[0])
    d0 = np.log(inc)
    lo = np.concatenate([[-0.999, 1e-4, 0.01], np.full(n, np.log(1e-8))])
    hi = np.concatenate([[0.999, 1.0, 0.5], np.full(n, np.log(5.0))])
    rng = np.random.default_rng(seed)
    starts = [np.concatenate([[-0.5, 0.5, 0.4], d0])]
    for _ in range(n_starts - 1):
        starts.append(np.concatenate([[rng.uniform(-0.9, 0.3), rng.uniform(0.1, 1.0),
                                       rng.uniform(0.05, 0.5)], d0]))
    best, best_cost = None, np.inf
    for x0 in starts:
        x0 = np.clip(x0, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
        try:
            res = least_squares(resid, x0, bounds=(lo, hi), method="trf", jac="2-point",
                                xtol=tol, ftol=tol, gtol=tol, max_nfev=max_nfev)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, res.cost
    if best is None:
        return None
    rho, eta, gamma, thetas = _unpack(best, n)
    span = hi - lo
    names = ("rho", "gj_eta", "gamma")  # gj_eta: eta(1+|rho|) at the GJ bound 2 (or its floor)
    hits = tuple(nm for i, nm in enumerate(names)
                 if best[i] <= lo[i] + 1e-6 * span[i] or best[i] >= hi[i] - 1e-6 * span[i])
    return SSVIFit(float(rho), float(eta), float(gamma), thetas, Ts, hits)
