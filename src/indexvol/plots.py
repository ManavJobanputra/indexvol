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
        ax.plot(kg, slice_iv(fit, kg, "svi") * 100, color=color, label=f"{fit.expiry} ({days} d)")
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("implied vol (%)")
    ax.set_title(f"{symbol} {e['snapshot'].date}: OTM close-price IVs (dots) and constrained SVI "
                 f"(lines), first {len(fits)} expiries")
    ax.legend(fontsize=8, title="expiry", title_fontsize=8)
    _save(fig, path)
    return True


def plot_surface(extras_list, symbol: str, path: Path) -> bool:
    """Implied vol over (k, T) for the latest session; blank where the surface is undefined."""
    rows = _by_symbol(extras_list, symbol)
    if not rows:
        return False
    e = rows[-1]
    surf = e["surface"]
    ts = np.array([f.T for f in surf.fits])
    k_lo = min(f.ks.min() for f in surf.fits)
    k_hi = max(f.ks.max() for f in surf.fits)
    t_max = min(ts.max(), 0.5)
    ks = np.linspace(k_lo, k_hi, 160)
    Ts = np.linspace(ts.min(), t_max, 120)
    K, T = np.meshgrid(ks, Ts)
    iv = np.ma.masked_invalid(surf.iv(K, T) * 100)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    im = ax.pcolormesh(K, T * config.DAYS_PER_YEAR, iv, shading="auto", cmap="Blues")
    fig.colorbar(im, ax=ax, label="implied vol (%)")
    for t in ts[ts <= t_max]:
        ax.axhline(t * config.DAYS_PER_YEAR, color=INK, lw=0.4, alpha=0.5)
    ax.set_xlabel("log-moneyness k = ln(K/F)")
    ax.set_ylabel("days to expiry")
    ax.set_title(f"{symbol} implied vol surface {e['snapshot'].date} (expiries up to 6 months; "
                 "grey lines = fitted expiries; blank = no data, not extrapolated)")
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


def plot_iv_vs_vix(metrics: dict, path: Path) -> bool:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    any_data = False
    for sym in config.SYMBOLS:
        s = sorted([x for x in metrics["snapshots"] if x["symbol"] == sym], key=lambda x: x["date"])
        d = pd.to_datetime([x["date"] for x in s])
        v = np.array([x["atm_iv_30d"] if x["atm_iv_30d"] is not None else np.nan for x in s])
        if np.isfinite(v).any():
            ax.plot(d, v * 100, marker="o", ms=3, color=SYMBOL_COLOR[sym],
                    label=f"{sym} 30-day ATM IV (surface)")
            any_data = True
    vix = {x["date"]: x["india_vix"] for x in metrics["snapshots"] if x["india_vix"] is not None}
    if vix:
        dv = sorted(vix)
        ax.plot(pd.to_datetime(dv), [vix[x] for x in dv], color=INK, ls="--", label="India VIX")
    if not any_data:
        plt.close(fig)
        return False
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%Y"))
    ax.set_ylabel("annualised vol (%)")
    ax.set_title("30-day ATM implied vol vs India VIX (gaps: no expiry at or within 30 days)")
    ax.legend(fontsize=8)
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
    plot_iv_vs_vix(metrics, figs_dir / "iv_vs_vix.png")
