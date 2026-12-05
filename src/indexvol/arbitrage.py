"""Arbitrage diagnostics: butterfly (Gatheral g) and calendar (total variance in T)."""

from __future__ import annotations

import numpy as np

from .svi import gatheral_g


def butterfly_violations(fits, n_grid: int = 201) -> int:
    """Count grid points where Gatheral g(k) < 0 across all fitted expiries."""
    violations = 0
    for f in fits:
        if f.params is None or len(f.ks) < 2:
            continue
        k_grid = np.linspace(f.ks.min(), f.ks.max(), n_grid)
        g = gatheral_g(f.params, k_grid)
        # ignore boundary jitter
        violations += int(np.sum(g < -1e-8))
    return violations


def calendar_violations(fits, n_grid: int = 101) -> int:
    """Count grid points where total variance decreases in T at fixed k.

    Only checked inside each consecutive pair's shared k range (no extrapolation).
    """
    ordered = sorted([f for f in fits if f.params is not None], key=lambda f: f.T)
    violations = 0
    for a, b in zip(ordered, ordered[1:], strict=False):
        lo = max(a.ks.min(), b.ks.min())
        hi = min(a.ks.max(), b.ks.max())
        if hi <= lo:
            continue
        k_grid = np.linspace(lo, hi, n_grid)
        wa = a.params.total_variance(k_grid)
        wb = b.params.total_variance(k_grid)
        violations += int(np.sum(wb < wa - 1e-8))
    return violations


def calendar_violations_surface(surface, k_grid, T_grid) -> int:
    violations = 0
    for k in k_grid:
        w = surface.total_variance(np.full_like(T_grid, k), T_grid)
        good = np.isfinite(w)
        if good.sum() < 2:
            continue
        wv = w[good]
        violations += int(np.sum(np.diff(wv) < -1e-8))
    return violations
