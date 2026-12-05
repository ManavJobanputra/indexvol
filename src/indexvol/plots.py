"""Figures generated from real data by ``indexvol report``. Nothing here is hand-edited.

Conventions: categorical colours in a fixed order (one colour per entity, never per rank);
one-signed magnitudes on a single-hue sequential map; dates on time axes; one y-axis per chart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import config  # noqa: E402
from .greeks import forward_curve, surface_greeks_at  # noqa: E402
from .metrics import MONEYNESS_BUCKETS, slice_iv  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SYMBOL_COLOR = {"NIFTY": SERIES[0], "BANKNIFTY": SERIES[1]}
INK = "#3d3d3a"
GRID = "#e4e3de"
DPI = 120

plt.rcParams.update({
    "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "legend.frameon": False,
    "lines.linewidth": 1.6,
})


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, metadata={"Software": None})
    plt.close(fig)


def _by_symbol(extras_list, symbol):
    rows = [e for e in extras_list if e["snapshot"].symbol == symbol and e["surface"].fits]
    return sorted(rows, key=lambda e: e["snapshot"].date)


def _ramp(n):
    """Ordinal blue ramp (light to dark) for ordered series such as maturities."""
    cmap = plt.get_cmap("Blues")
    return [cmap(0.35 + 0.6 * i / max(1, n - 1)) for i in range(n)]


def plot_smiles(extras_list, symbol: str, path: Path, max_expiries: int = 6) -> bool:
    rows = _by_symbol(extras_list, symbol)
    if not rows:
        return False
    e = rows[-1]
    fits = [f for f in e["surface"].fits][:max_expiries]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for fit, color in zip(fits, _ramp(len(fits)), strict=True):
        days = int(round(fit.T * config.DAYS_PER_YEAR))
        ax.scatter(fit.ks, fit.ivs * 100, s=9, color=color, alpha=0.8, linewidths=0)
        kg = np.linspace(fit.ks.min(), fit.ks.max(), 200)
        label = f"{fit.expiry} ({days} d)"
        if fit.thin:
            label += f", thin: median {fit.median_volume:.0f} lots"
        ax.plot(kg, slice_iv(fit, kg, "svi") * 100, color=color, label=label,
                ls="--" if fit.thin else "-")
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(f"{symbol} {e['snapshot'].date}: OTM close-price IVs (dots) and constrained SVI "
                 f"(lines), first {len(fits)} expiries")
    ax.legend(fontsize=8, title="expiry", title_fontsize=8)
    _save(fig, path)
    return True


def plot_surface(extras_list, symbol: str, path: Path,
                 days=(7, 14, 30, 60, 90, 180)) -> bool:
    """The fitted surface on the latest session, read two ways: smiles at fixed maturities
    (left) and ATM vol against maturity (right). Lines stop where the surface is undefined."""
    rows = _by_symbol(extras_list, symbol)
    if not rows:
        return False
    e = rows[-1]
    surf = e["surface"]
    ts = np.array([f.T for f in surf.fits]) * config.DAYS_PER_YEAR
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [3, 2]})
    shown = [d for d in days if ts.min() <= d <= ts.max()]
    for d, color in zip(shown, _ramp(len(shown)), strict=True):
        T = d / config.DAYS_PER_YEAR
        lo, hi = surf.k_domain(np.array([T]))
        if not np.isfinite(lo[0]):
            continue
        k = np.linspace(lo[0], hi[0], 200)
        ax.plot(k, surf.iv(k, T) * 100, color=color, label=f"{d} days")
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title("smiles at fixed maturities")
    ax.legend(fontsize=8, title="maturity", title_fontsize=8)
    tt = np.geomspace(ts.min(), ts.max(), 300)
    ax2.plot(tt, surf.iv(np.zeros_like(tt), tt / config.DAYS_PER_YEAR) * 100, color=SERIES[0])
    ax2.scatter(ts, surf.iv(np.zeros_like(ts), ts / config.DAYS_PER_YEAR) * 100, s=14,
                color=SERIES[0], zorder=3, label="fitted expiries")
    ax2.set_xscale("log")
    ax2.set_xlabel("days to expiry (log scale)")
    ax2.set_ylabel("ATM implied vol, k = 0 (%)")
    ax2.set_title("ATM term structure")
    ax2.legend(fontsize=8)
    fig.suptitle(f"{symbol} implied vol surface, {e['snapshot'].date} (total variance linear in "
                 "maturity between expiries; no extrapolation)", fontsize=10)
    _save(fig, path)
    return True


def plot_atm_term(extras_list, symbol: str, path: Path, n_dates: int = 4) -> bool:
    rows = _by_symbol(extras_list, symbol)
    if not rows:
        return False
    idx = sorted({int(round(i)) for i in np.linspace(0, len(rows) - 1, min(n_dates, len(rows)))})
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for color, i in zip(SERIES, idx, strict=False):
        e = rows[i]
        surf = e["surface"]
        ts = np.array([f.T for f in surf.fits])
        atm = np.array([float(surf.iv(0.0, t).ravel()[0]) for t in ts]) * 100
        days = ts * config.DAYS_PER_YEAR
        good = np.isfinite(atm)
        ax.plot(days[good], atm[good], marker="o", ms=4, color=color, label=e["snapshot"].date)
    ax.set_xscale("log")
    ax.set_xlabel("days to expiry (log scale)")
    ax.set_ylabel("ATM implied vol at k = 0 (%)")
    ax.set_title(f"{symbol} ATM term structure on {len(idx)} dates across the sample")
    ax.legend(fontsize=8, title="trade date", title_fontsize=8)
    _save(fig, path)
    return True


def plot_greek_heatmaps(extras_list, symbol: str, prefix: Path) -> list[Path]:
    rows = _by_symbol(extras_list, symbol)
    if not rows:
        return []
    e = rows[-1]
    surf, rate = e["surface"], e["snapshot"].rate
    ts = np.array([f.T for f in surf.fits])
    ks = np.linspace(-0.08, 0.08, 81)
    Ts = np.linspace(ts.min(), min(ts.max(), 0.5), 80)
    K, T = np.meshgrid(ks, Ts)
    F = forward_curve(surf.fits, T)
    g = surface_greeks_at(surf, K, T, rate, F, "C")
    out = []
    specs = (
        ("delta", "call delta (dV/dF)", g["delta"], "Blues"),
        ("gamma", "call gamma (per index point)", g["gamma"], "Blues"),
        ("vega", "call vega (index points per 1 vol point)", g["vega_per_volpt"], "Blues"),
        ("theta", "call theta (index points per calendar day; all negative)",
         -g["theta_per_day"], "Blues"),
    )
    for name, label, data, cmap in specs:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        im = ax.pcolormesh(K, T * config.DAYS_PER_YEAR, np.ma.masked_invalid(data),
                           shading="auto", cmap=cmap)
        cb_label = label if name != "theta" else "minus theta (index points per day)"
        fig.colorbar(im, ax=ax, label=cb_label)
        ax.grid(False)
        ax.set_xlabel("log-moneyness k = ln(K/F)")
        ax.set_ylabel("days to expiry")
        ax.set_title(f"{symbol} {label}\nfrom the fitted surface, {e['snapshot'].date}, "
                     f"forward from the parity curve, rate {rate:.2%}")
        path = prefix.parent / f"{prefix.name}_{name}.png"
        _save(fig, path)
        out.append(path)
    return out


def plot_error_by_moneyness(extras_list, symbol: str, path: Path) -> bool:
    """Held-out error by |k| bucket, pooled over every session; SVI vs PCHIP side by side."""
    pooled = {}
    for e in extras_list:
        if e["snapshot"].symbol != symbol:
            continue
        for model, d in e["holdout_errors"].items():
            acc = pooled.setdefault(model, {"rel": [], "k": []})
            acc["rel"].append(d["rel"])
            acc["k"].append(d["k"])
    if not pooled:
        return False
    fig, ax = plt.subplots(figsize=(8, 4.5))
    names = [b[0] for b in MONEYNESS_BUCKETS]
    labels = [f"{lo:.2f}-{hi:.2f}" if np.isfinite(hi) else f">= {lo:.2f}"
              for _, lo, hi in MONEYNESS_BUCKETS]
    width = 0.38
    for j, (model, color) in enumerate(zip(sorted(pooled), SERIES, strict=False)):
        rel = np.concatenate(pooled[model]["rel"])
        absk = np.abs(np.concatenate(pooled[model]["k"]))
        meds, ns = [], []
        for _, lo, hi in MONEYNESS_BUCKETS:
            m = (absk >= lo) & (absk < hi)
            meds.append(np.median(rel[m]) * 100 if m.any() else np.nan)
            ns.append(int(m.sum()))
        x = np.arange(len(names)) + (j - 0.5) * width
        ax.bar(x, meds, width=width * 0.92, color=color, label=model.upper())
    ax.set_xticks(np.arange(len(names)), [f"{lb}\n(n={n})" for lb, n in zip(labels, ns,
                                                                         strict=True)])
    ax.set_xlabel("|log-moneyness| bucket")
    ax.set_ylabel("median abs error vs close (% of price)")
    ax.set_title(f"{symbol}: held-out strike error by moneyness, all sessions pooled")
    ax.legend()
    _save(fig, path)
    return True


def plot_vix(metrics: dict, path: Path) -> bool:
    s = sorted([x for x in metrics["snapshots"] if x["symbol"] == "NIFTY"],
               key=lambda x: x["date"])
    if not s:
        return False
    d = pd.to_datetime([x["date"] for x in s])

    def series(get):
        return np.array([get(x) if get(x) is not None else np.nan for x in s], dtype=float)

    vix = series(lambda x: x.get("india_vix"))
    rep = series(lambda x: (x.get("vix_replica") or {}).get("vix_replica")) * 100
    atm = series(lambda x: x.get("atm_iv_30d")) * 100
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(d, vix, color=INK, ls="--", label="India VIX (NSE, from order-book quotes)")
    ax.plot(d, rep, color=SERIES[1], label="VIX-style replica from close prices (this repo)")
    ax.plot(d, atm, color=SERIES[0], label="NIFTY 30-day ATM implied vol (surface)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
    ax.set_ylabel("annualised vol (%)")
    ax.set_title("NIFTY: India VIX, a replica of its method on close prices, and ATM vol")
    ax.legend(fontsize=8)
    _save(fig, path)
    return True


def plot_factors(metrics: dict, symbol: str, path: Path) -> bool:
    s = sorted([x for x in metrics["snapshots"] if x["symbol"] == symbol],
               key=lambda x: x["date"])
    if not s:
        return False
    d = pd.to_datetime([x["date"] for x in s])

    def series(key, scale=100.0):
        vals = [x["factors"].get(key) for x in s]
        return np.array([np.nan if v is None else v for v in vals], dtype=float) * scale

    fig, axes = plt.subplots(4, 1, figsize=(8, 8.5), sharex=True)
    rv = np.array([x.get("realised_vol_20d") if x.get("realised_vol_20d") is not None
                   else np.nan for x in s], dtype=float) * 100
    axes[0].plot(d, series("atm_30d"), color=SERIES[0], label="30-day ATM implied vol")
    axes[0].plot(d, rv, color=SERIES[1], label="20-session realised vol of the index close")
    axes[0].set_ylabel("vol (%)")
    axes[0].legend(fontsize=8)
    panels = ((axes[1], "rr25_30d", "25-delta risk reversal\n(call - put, vol pts)"),
              (axes[2], "bf25_30d", "25-delta butterfly\n(vol pts)"),
              (axes[3], "slope_30_90", "ATM 90d - 30d\n(vol pts)"))
    for ax, key, label in panels:
        ax.plot(d, series(key), color=SERIES[0])
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_ylabel(label)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
    axes[0].set_title(f"{symbol} daily surface factors, {len(s)} sessions\n"
                      "(descriptive only: too short a sample for any trading conclusion)")
    _save(fig, path)
    return True


def write_figures(extras_list, metrics: dict, figs_dir: Path) -> None:
    figs_dir.mkdir(parents=True, exist_ok=True)
    for path in figs_dir.glob("*.png"):
        path.unlink()
    for symbol in config.SYMBOLS:
        slug = symbol.lower()
        plot_surface(extras_list, symbol, figs_dir / f"surface_{slug}.png")
        plot_smiles(extras_list, symbol, figs_dir / f"smiles_{slug}.png")
        plot_atm_term(extras_list, symbol, figs_dir / f"atm_term_{slug}.png")
        plot_greek_heatmaps(extras_list, symbol, figs_dir / f"greeks_{slug}")
        plot_error_by_moneyness(extras_list, symbol, figs_dir / f"error_moneyness_{slug}.png")
    plot_vix(metrics, figs_dir / "vix_replica.png")
    for symbol in config.SYMBOLS:
        plot_factors(metrics, symbol, figs_dir / f"factors_{symbol.lower()}.png")
