"""Raw SVI smile in total variance, fitted per expiry.

    w(k) = a + b * (rho*(k - m) + sqrt((k - m)^2 + s^2)),   k = ln(K/F),  w = sigma^2 T

Two fitting modes, both deterministic (fixed seed, fixed starts):

* ``constrained=True`` (default). The parameters are re-expressed so that three conditions hold
  exactly by construction, and two more are imposed as penalties:

  - minimum total variance ``a + b s sqrt(1 - rho^2) = v >= 0`` (we fit ``v`` directly);
  - Roger Lee's moment bound on the wing slopes, ``b (1 + |rho|) <= 2`` (we fit ``c = b(1+|rho|)``
    with ``0 < c <= 2``);
  - ``|rho| < 1`` and ``s > 0`` (box bounds);
  - no butterfly arbitrage: Gatheral's density condition ``g(k) >= 0`` on the observed k range,
    as a hinge penalty;
  - optionally no calendar arbitrage against the previous (shorter) expiry,
    ``w(k) >= w_prev(k)`` on the k range both observe, as a hinge penalty.

* ``constrained=False``: the original unconstrained raw-SVI least squares, kept so the effect of
  the constraints can be measured.

The fit reports which bounds it ended on (``on_bound``); a fit on a bound is suspect and counted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from . import config

PENALTY = 1e3  # weight of the arbitrage hinge penalties relative to the relative-w residuals
N_PENALTY_GRID = 101
CAL_GRID = 101  # = arbitrage.calendar_violations n_grid
# Penalties push slightly inside the feasible set so that a hinge residual of ~0 does not leave
# g(k) or the calendar gap a hair below zero between grid points.
G_MARGIN = 1e-3  # on Gatheral's g (dimensionless, ~1 at the money)
CAL_MARGIN = 1e-3  # on w - w_prev, relative to the median total variance
# All data residuals are dimensionless relative errors (relative total variance, or implied vol
# relative to the expiry's median implied vol), so one penalty weight means the same in every mode.
WEIGHTINGS = ("vega", "none", "iv")


@dataclass
class SVIParams:
    a: float
    b: float
    rho: float
    m: float
    s: float
    converged: bool
    n_points: int
    status: str = "ok"
    on_bound: tuple[str, ...] = field(default_factory=tuple)

    def total_variance(self, k):
        k = np.asarray(k, dtype=float)
        return self.a + self.b * (
            self.rho * (k - self.m) + np.sqrt((k - self.m) ** 2 + self.s ** 2)
        )

    def derivatives(self, k):
        """(w, w', w'') analytically."""
        k = np.asarray(k, dtype=float)
        u = k - self.m
        q = np.sqrt(u * u + self.s * self.s)
        w = self.a + self.b * (self.rho * u + q)
        return w, self.b * (self.rho + u / q), self.b * self.s * self.s / q ** 3

    @property
    def wing_slope(self) -> float:
        """Largest asymptotic slope of total variance, b (1 + |rho|); Lee requires <= 2."""
        return float(self.b * (1.0 + abs(self.rho)))


def _failed(n: int, status: str) -> SVIParams:
    return SVIParams(np.nan, np.nan, np.nan, np.nan, np.nan, False, n, status)


def svi_w(params: SVIParams, k):
    return params.total_variance(k)


def gatheral_g(params: SVIParams, k) -> np.ndarray:
    """Gatheral's g(k) (analytic derivatives); g >= 0 is required for a non-negative density."""
    w, w1, w2 = params.derivatives(k)
    k = np.asarray(k, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (1 - k * w1 / (2 * w)) ** 2 - (w1 * w1 / 4) * (1 / w + 0.25) + w2 / 2


def iv_from_total_variance(w, T):
    w = np.asarray(w, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.sqrt(np.maximum(w, 0.0) / T)


# --- constrained parameterisation: theta = (v, c, rho, m, log_s) -------------------------------

def _to_raw(theta):
    v, c, rho, m, log_s = theta
    s = np.exp(log_s)
    b = c / (1.0 + abs(rho))
    a = v - b * s * np.sqrt(1.0 - rho * rho)
    return a, b, rho, m, s


def _w_constrained(theta, k):
    a, b, rho, m, s = _to_raw(theta)
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))


def _jac_w_constrained(theta, k):
    """d w / d theta for theta = (v, c, rho, m, log_s), shape (len(k), 5)."""
    v, c, rho, m, log_s = theta
    s = np.exp(log_s)
    r = np.sqrt(1.0 - rho * rho)
    sgn = 1.0 if rho >= 0 else -1.0
    b = c / (1.0 + abs(rho))
    u = k - m
    q = np.sqrt(u * u + s * s)
    h = rho * u + q - s * r
    db_drho = -c * sgn / (1.0 + abs(rho)) ** 2
    return np.column_stack([
        np.ones_like(k),
        h / (1.0 + abs(rho)),
        db_drho * h + b * (u + s * rho / r),
        -b * (rho + u / q),
        b * (s * s / q - s * r),
    ])


class _Problem:
    """Residuals: weighted relative total-variance misfit, plus arbitrage hinge penalties."""

    def __init__(self, k, w_target, weights, grid, floor, T, weighting):
        self.k = k
        self.w_target = w_target
        self.scale = float(np.median(w_target))
        self.sw = np.sqrt(weights) if weighting == "vega" else np.ones_like(k)
        self.grid = grid
        self.floor = floor  # (grid_cal, w_prev) or None
        self.T = T
        self.iv_target = np.sqrt(w_target / T)
        self.iv_scale = float(np.median(self.iv_target))
        self.weighting = weighting

    def _penalties(self, theta):
        p = SVIParams(*_to_raw(theta), converged=True, n_points=0)
        g = gatheral_g(p, self.grid)
        g = np.where(np.isfinite(g), g, -1.0)
        out = [PENALTY * np.maximum(0.0, G_MARGIN - g)]
        if self.floor is not None:
            kc, w_prev = self.floor
            gap = (w_prev - p.total_variance(kc)) / self.scale + CAL_MARGIN
            out.append(PENALTY * np.maximum(0.0, gap))
        return np.concatenate(out)

    def _data(self, theta):
        w = _w_constrained(theta, self.k)
        if self.weighting == "iv":  # implied-vol residual relative to the median implied vol
            return (np.sqrt(np.maximum(w, 1e-12) / self.T) - self.iv_target) / self.iv_scale
        return self.sw * (w - self.w_target) / self.scale

    def residuals(self, theta):
        return np.concatenate([self._data(theta), self._penalties(theta)])

    def jacobian(self, theta):
        jw = _jac_w_constrained(theta, self.k)
        if self.weighting == "iv":
            w = np.maximum(_w_constrained(theta, self.k), 1e-12)
            jd = jw / (2.0 * np.sqrt(w * self.T))[:, None] / self.iv_scale
        else:
            jd = self.sw[:, None] * jw / self.scale
        # Penalties: a hinge is flat (zero gradient) wherever it is inactive, so only the active
        # grid points need a derivative; those are taken by central differences.
        base = self._penalties(theta)
        jp = np.zeros((base.size, 5))
        active = base > 0
        if active.any():
            for j in range(5):
                h = 1e-7 * max(1.0, abs(theta[j]))
                up, dn = theta.copy(), theta.copy()
                up[j] += h
                dn[j] -= h
                jp[active, j] = ((self._penalties(up) - self._penalties(dn)) / (2 * h))[active]
        return np.vstack([jd, jp])


def _prepare(k, iv, T, vega):
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    mask = np.isfinite(k) & np.isfinite(iv) & (iv > 0)
    if vega is not None:
        vega = np.asarray(vega, dtype=float)
        mask &= np.isfinite(vega)
    k, iv = k[mask], iv[mask]
    w_target = iv * iv * float(T)
    if vega is not None:
        weights = np.maximum(vega[mask], 0.0)
        if weights.max() <= 0:
            weights = np.ones_like(k)
        weights = np.maximum(weights / weights.max(), 1e-6)
    else:
        weights = np.ones_like(k)
    return k, w_target, weights


def _starts(k, w_target, n_starts, seed):
    rng = np.random.default_rng(seed)
    w_med = float(np.median(w_target))
    k_range = float(k.max() - k.min()) + 1e-6
    starts = [np.array([0.9 * float(w_target.min()), 0.1, -0.3, 0.0, np.log(0.1)])]
    for _ in range(n_starts - 1):
        starts.append(np.array([
            rng.uniform(0.0, max(w_med, 1e-6)),
            rng.uniform(1e-3, 1.0),
            rng.uniform(-0.9, 0.5),
            rng.uniform(k.min(), k.max()),
            rng.uniform(np.log(0.02), np.log(max(0.05, k_range))),
        ]))
    return starts


def _bound_names(x, lo, hi, names):
    span = hi - lo
    hit = []
    for i, nm in enumerate(names):
        if nm is None:
            continue
        if x[i] <= lo[i] + 1e-6 * span[i] or x[i] >= hi[i] - 1e-6 * span[i]:
            hit.append(nm)
    return tuple(hit)


def fit_svi(k, iv, T, vega=None, n_starts: int = 6, seed: int = 12345, constrained: bool = True,
            calendar_floor=None, tol: float = 1e-10, max_nfev: int = 400,
            weighting: str = "vega") -> SVIParams:
    """Fit SVI to one expiry. ``iv`` in decimals, ``T`` in years, ``vega`` optional weights.

    ``calendar_floor``: one ``(params, k_lo, k_hi)`` or a list of them, one per shorter expiry;
    adds the calendar penalty ``w >= w_prev`` on each earlier expiry's observed range
    (constrained mode only).

    ``weighting`` (constrained mode): ``"vega"`` vega-weighted relative total-variance residuals
    (the original choice), ``"none"`` unweighted relative total variance, ``"iv"`` implied-vol
    residuals relative to the expiry's median implied vol.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}")
    k, w_target, weights = _prepare(k, iv, T, vega)
    n = k.size
    if n < config.MIN_STRIKES_FOR_SVI:
        return _failed(n, "too_few_points")
    if not constrained:
        return _fit_raw(k, w_target, weights, n_starts, seed, tol, max_nfev)

    k_range = float(k.max() - k.min()) + 1e-6
    w_max = float(w_target.max())
    lo = np.array([0.0, 1e-6, -0.999, k.min() - k_range, np.log(1e-4)])
    hi = np.array([w_max, 2.0, 0.999, k.max() + k_range, np.log(2.0 * k_range + 1.0)])
    grid = np.linspace(k.min(), k.max(), N_PENALTY_GRID)
    floor = None
    if calendar_floor is not None:
        floors = [calendar_floor] if isinstance(calendar_floor, tuple) else list(calendar_floor)
        # one grid per earlier expiry over the k range both observe: the same grid as the
        # calendar check in arbitrage.py, so the fit penalises exactly the points that are counted
        grids, w_prev = [], []
        for prev, k_lo, k_hi in floors:
            lo_, hi_ = max(k_lo, k.min()), min(k_hi, k.max())
            if hi_ > lo_:
                kc = np.linspace(lo_, hi_, CAL_GRID)
                grids.append(kc)
                w_prev.append(prev.total_variance(kc))
        if grids:
            floor = (np.concatenate(grids), np.concatenate(w_prev))
    prob = _Problem(k, w_target, weights, grid, floor, float(T), weighting)

    best, best_cost = None, np.inf
    for x0 in _starts(k, w_target, n_starts, seed):
        x0 = np.clip(x0, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo))
        try:
            res = least_squares(prob.residuals, x0, jac=prob.jacobian, bounds=(lo, hi),
                                method="trf", xtol=tol, ftol=tol, gtol=tol, max_nfev=max_nfev)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, res.cost
    if best is None:
        return _failed(n, "optimiser_failed")
    a, b, rho, m, s = _to_raw(best)
    hits = list(_bound_names(best, lo, hi, ("min_var", None, "rho", "m", "s")))
    if best[1] >= hi[1] - 1e-6 * (hi[1] - lo[1]):
        hits.append("lee")
    if best[1] <= lo[1] + 1e-6 * (hi[1] - lo[1]):
        hits.append("b")
    return SVIParams(float(a), float(b), float(rho), float(m), float(s), True, n, "ok",
                     tuple(hits))


# --- unconstrained raw SVI (the original fit, kept as a comparison) -----------------------------

def _raw_residuals(theta, k, w_target, sw):
    a, b, rho, m, log_s = theta
    s = np.exp(log_s)
    return sw * (a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s)) - w_target)


def _raw_jacobian(theta, k, w_target, sw):
    a, b, rho, m, log_s = theta
    s = np.exp(log_s)
    u = k - m
    q = np.sqrt(u * u + s * s)
    return sw[:, None] * np.column_stack(
        [np.ones_like(k), rho * u + q, b * u, -b * (rho + u / q), b * s * s / q])


def _fit_raw(k, w_target, weights, n_starts, seed, tol, max_nfev) -> SVIParams:
    n = k.size
    rng = np.random.default_rng(seed)
    w_med = float(np.median(w_target))
    k_range = float(k.max() - k.min()) + 1e-6
    lo = np.array([-2.0 * abs(w_med) - 1.0, 1e-6, -0.999, k.min() - k_range, np.log(1e-4)])
    hi = np.array([float(w_target.max()) + 1.0, 5.0, 0.999, k.max() + k_range,
                   np.log(2.0 * k_range + 1.0)])
    starts = [np.array([max(w_med, 1e-4), 0.1, -0.3, 0.0, np.log(0.1)])]
    for _ in range(n_starts - 1):
        starts.append(np.array([
            rng.uniform(lo[0] * 0.3, max(w_med, 1e-4)), rng.uniform(1e-3, 1.0),
            rng.uniform(-0.9, 0.5), rng.uniform(k.min(), k.max()),
            rng.uniform(np.log(0.02), np.log(max(0.05, k_range))),
        ]))
    sw = np.sqrt(weights)
    best, best_cost = None, np.inf
    for x0 in starts:
        x0 = np.clip(x0, lo + 1e-9, hi - 1e-9)
        try:
            res = least_squares(_raw_residuals, x0, args=(k, w_target, sw), bounds=(lo, hi),
                                jac=_raw_jacobian, method="trf", max_nfev=max_nfev,
                                xtol=tol, ftol=tol, gtol=tol)
        except (ValueError, np.linalg.LinAlgError):
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, res.cost
    if best is None:
        return _failed(n, "optimiser_failed")
    a, b, rho, m, log_s = best
    s = float(np.exp(log_s))
    ok = bool(b >= 0 and abs(rho) < 1 and s > 0 and a + b * s * np.sqrt(1 - rho ** 2) >= -1e-12)
    hits = _bound_names(best, lo, hi, ("a", "b", "rho", "m", "s"))
    return SVIParams(float(a), float(b), float(rho), float(m), s, ok, n,
                     "ok" if ok else "negative_variance", hits)
