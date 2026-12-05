"""Figures generated from real data. Each figure is committed under docs/figures/."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import cm  # noqa: E402

from . import config  # noqa: E402

FIGSIZE = (8, 5)
DPI = 110


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_surface_3d(extras_list, symbol: str, path: Path) -> bool:
    rows = [e for e in extras_list if e["snapshot"].symbol == symbol]
    rows = [e for e in rows if e["surface"].fits]
    if not rows:
        return False
    e = max(rows, key=lambda r: r["metrics"]["n_iv_converged"])
    surf = e["surface"]
    ts = np.array([f.T for f in surf.fits])
    ks = np.linspace(max(f.ks.min() for f in surf.fits), min(f.ks.max() for f in surf.fits), 40)
    Ts = np.linspace(ts.min(), ts.max(), 40)
    K, T = np.meshgrid(ks, Ts)
    IV = surf.iv(K, T)
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(K, T, IV * 100, cmap=cm.viridis, linewidth=0, antialiased=True)
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("maturity T (years)")
    ax.set_zlabel("implied vol (%)")
    ax.set_title(f"{symbol} implied volatility surface {e['snapshot'].date}")
    _save(fig, path)
    return True


def plot_smiles(extras_list, symbol: str, path: Path) -> bool:
    rows = [e for e in extras_list if e["snapshot"].symbol == symbol]
    rows = [e for e in rows if e["surface"].fits]
    if not rows:
        return False
    e = max(rows, key=lambda r: r["metrics"]["n_iv_converged"])
    surf = e["surface"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    cmap = plt.get_cmap("viridis")
    fits_sorted = sorted(surf.fits, key=lambda f: f.T)
    for i, fit in enumerate(fits_sorted):
        color = cmap(i / max(1, len(fits_sorted) - 1))
        g = e["otm"][e["otm"]["expiry"] == fit.expiry]
        k_mkt = np.log(g["strike"].to_numpy() / g["forward"].to_numpy())
        ax.scatter(k_mkt, g["iv"].to_numpy() * 100, s=10, color=color, alpha=0.6)
        k_grid = np.linspace(fit.ks.min(), fit.ks.max(), 100)
        iv_fit = np.sqrt(np.maximum(fit.params.total_variance(k_grid), 0) / fit.T) * 100
        ax.plot(k_grid, iv_fit, color=color, lw=1.3, label=f"{fit.expiry} (T={fit.T:.2f})")
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(f"{symbol} smiles: market points and SVI fits {e['snapshot'].date}")
    ax.legend(fontsize=6, ncol=2)
    _save(fig, path)
    return True


def plot_atm_term(extras_list, symbol: str, path: Path) -> bool:
    rows = [e for e in extras_list if e["snapshot"].symbol == symbol]
    rows = [e for e in rows if e["surface"].fits]
    if not rows:
        return False
    fig, ax = plt.subplots(figsize=FIGSIZE)
    dates = sorted({e["snapshot"].date for e in rows})
    for date in dates[:3]:
        e = next(r for r in rows if r["snapshot"].date == date)
        surf = e["surface"]
        ts = np.array([f.T for f in surf.fits])
        atm = np.array([float(np.asarray(surf.iv(0.0, t)).ravel()[0]) for t in ts]) * 100
        ax.plot(ts, atm, marker="o", ms=3, label=date)
    ax.set_xlabel("maturity T (years)")
    ax.set_ylabel("ATM implied vol (%)")
    ax.set_title(f"{symbol} ATM term structure")
    ax.legend(fontsize=7)
    _save(fig, path)
    return True


def plot_greek_heatmaps(extras_list, symbol: str, path_prefix: Path) -> list[Path]:
    from .greeks import surface_greeks_at

    rows = [e for e in extras_list if e["snapshot"].symbol == symbol]
    rows = [e for e in rows if e["surface"].fits]
    if not rows:
        return []
    e = max(rows, key=lambda r: r["metrics"]["n_iv_converged"])
    surf = e["surface"]
    ts = np.array([f.T for f in surf.fits])
    ks = np.linspace(max(f.ks.min() for f in surf.fits), min(f.ks.max() for f in surf.fits), 30)
    Ts = np.linspace(ts.min(), ts.max(), 30)
    K, T = np.meshgrid(ks, Ts)
    greeks = surface_greeks_at(surf, K, T, config.RATE, "C")
    out = []
    for name, label, scale in (
        ("delta", "Delta", 1.0),
        ("gamma", "Gamma", 1.0),
        ("vega", "Vega (per 1.0 vol)", 1.0),
        ("theta", "Theta (per year)", 1.0),
    ):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        data = greeks[name] * scale
        im = ax.pcolormesh(K, T, data, shading="auto", cmap="RdBu_r")
        fig.colorbar(im, ax=ax, label=label)
        ax.set_xlabel("log-moneyness k")
        ax.set_ylabel("maturity T (years)")
        ax.set_title(f"{symbol} {label} across the fitted surface {e['snapshot'].date}")
        path = path_prefix.parent / f"{path_prefix.name}_{name}.png"
        _save(fig, path)
        out.append(path)
    return out


def plot_error_by_moneyness(extras_list, symbol: str, path: Path) -> bool:
    rows = [e for e in extras_list if e["snapshot"].symbol == symbol]
    rows = [e for e in rows if len(e["rel_errors"])]
    if not rows:
        return False
    e = max(rows, key=lambda r: r["metrics"]["n_iv_converged"])
    otm = e["otm"]
    fig, ax = plt.subplots(figsize=FIGSIZE)
    buckets = [(0.0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 10.0)]
    labels, meds = [], []
    for fit in e["fits"]:
        if fit.params is None:
            continue
        g = otm[otm["expiry"] == fit.expiry]
        from .metrics import _surface_price_error
        errs = _surface_price_error(fit, g)
        obs = g["close"].to_numpy()
        k = np.abs(np.log(g["strike"].to_numpy() / g["forward"].to_numpy()))
        for lo, hi in buckets:
            m = (k >= lo) & (k < hi)
            good = m & np.isfinite(errs) & (obs > 0)
            if good.sum():
                pass
    # aggregate relative error by |k| bucket across all fits
    per_bucket = {b: [] for b in buckets}
    for fit in e["fits"]:
        if fit.params is None:
            continue
        g = otm[otm["expiry"] == fit.expiry]
        from .metrics import _surface_price_error
        errs = _surface_price_error(fit, g)
        obs = g["close"].to_numpy()
        k = np.abs(np.log(g["strike"].to_numpy() / g["forward"].to_numpy()))
        for lo, hi in buckets:
            m = (k >= lo) & (k < hi) & np.isfinite(errs) & (obs > 0)
            per_bucket[(lo, hi)].extend((errs[m] / obs[m]).tolist())
    for (lo, hi) in buckets:
        labels.append(f"{lo:.2f}-{hi:.2f}")
        vals = per_bucket[(lo, hi)]
        meds.append(np.median(vals) if vals else np.nan)
    ax.bar(labels, np.array(meds) * 100, color="steelblue")
    ax.set_xlabel("|log-moneyness| bucket")
    ax.set_ylabel("median absolute relative price error (%)")
    ax.set_title(f"{symbol} surface repricing error by moneyness {e['snapshot'].date}")
    _save(fig, path)
    return True


def plot_iv_history(extras_list, path: Path) -> bool:
    fig, ax = plt.subplots(figsize=FIGSIZE)
    any_data = False
    for symbol in config.SYMBOLS:
        rows = sorted(
            [e for e in extras_list if e["snapshot"].symbol == symbol and "metrics" in e],
            key=lambda r: r["snapshot"].date,
        )
        if not rows:
            continue
        dates = [r["snapshot"].date for r in rows]
        ivs = [r["metrics"]["atm_iv_30d"] for r in rows]
        vix = [r["metrics"]["india_vix"] for r in rows]
        xs = np.arange(len(dates))
        good = np.array([np.isfinite(v) if v is not None else False for v in ivs])
        if good.any():
            ax.plot(xs[good], np.array([ivs[i] for i in np.where(good)[0]]) * 100,
                    marker="o", ms=3, label=f"{symbol} 30d ATM IV")
            any_data = True
        gv = np.array([np.isfinite(v) if v is not None else False for v in vix])
        if gv.any() and symbol == config.SYMBOLS[0]:
            ax.plot(xs[gv], [vix[i] for i in np.where(gv)[0]], ls="--", color="black",
                    label="India VIX")
    if not any_data:
        plt.close(fig)
        return False
    ax.set_xlabel("session index")
    ax.set_ylabel("vol (%)")
    ax.set_title("30-day ATM implied vol vs India VIX")
    ax.legend(fontsize=7)
    _save(fig, path)
    return True
