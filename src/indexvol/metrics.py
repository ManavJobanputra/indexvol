"""Metric pipeline for one snapshot: clean -> forwards -> OTM -> SVI -> diagnostics.

All numbers reported come from this module running on raw bhavcopy files. No number is
typed by hand. Errors reported separately:
  - solver round trip: invert IV then reprice (near zero by construction)
  - surface repricing: fitted-surface price vs observed close
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .arbitrage import butterfly_violations, calendar_violations
from .clean import build_snapshot
from .data import read_bhavcopy, read_vix, vix_path
from .pricing import black76_greeks, black76_price
from .surface import Surface, fit_expiries


def _vega_column(rows: pd.DataFrame) -> np.ndarray:
    out = np.empty(len(rows))
    for i, row in enumerate(rows.itertuples(index=False)):
        out[i] = black76_greeks(
            float(row.forward), float(row.strike), float(row.T), config.RATE,
            float(row.iv), row.opt_type,
        )["vega"]
    return out


def select_otm(rows: pd.DataFrame) -> pd.DataFrame:
    """OTM options only: puts at or below forward, calls at or above forward."""
    otm = rows[
        ((rows["opt_type"] == "P") & (rows["strike"] <= rows["forward"]))
        | ((rows["opt_type"] == "C") & (rows["strike"] >= rows["forward"]))
    ].copy()
    return otm


def _surface_price_error(fit, rows: pd.DataFrame) -> np.ndarray:
    """Abs price error of fitted surface vs observed close, per option in ``fit``'s expiry."""
    if fit.params is None:
        return np.array([])
    k = np.log(rows["strike"].to_numpy() / rows["forward"].to_numpy())
    w = fit.params.total_variance(k)
    iv_fit = np.sqrt(np.maximum(w, 0.0) / fit.T)
    errs = []
    for iv_f, row in zip(iv_fit, rows.itertuples(index=False), strict=False):
        if not np.isfinite(iv_f) or iv_f <= 0:
            errs.append(np.nan)
            continue
        p = black76_price(float(row.forward), float(row.strike), float(row.T),
                          config.RATE, float(iv_f), row.opt_type)
        errs.append(abs(p - float(row.close)))
    return np.array(errs)


def _holdout_errors(otm: pd.DataFrame, seed: int = 12345) -> tuple[float, float]:
    """Leave out every fourth strike per expiry; return (svi_med_rel, pchip_med_rel)."""
    svi_errs: list[float] = []
    pchip_errs: list[float] = []
    for _, g in otm.groupby("expiry", sort=True):
        g = g[np.isfinite(g["iv"]) & (g["iv"] > 0)].copy()
        if len(g) < config.MIN_STRIKES_FOR_SVI + 2:
            continue
        g = g.sort_values("strike").reset_index(drop=True)
        held = np.zeros(len(g), dtype=bool)
        held[3::4] = True
        train, test = g[~held], g[held]
        if len(test) == 0 or len(train) < config.MIN_STRIKES_FOR_SVI:
            continue
        T = float(g["T"].iloc[0])
        F = float(g["forward"].iloc[0])
        k_tr = np.log(train["strike"].to_numpy() / F)
        iv_tr = train["iv"].to_numpy()
        vega_tr = train["vega"].to_numpy()
        from .svi import fit_svi
        params = fit_svi(k_tr, iv_tr, T, vega=vega_tr, seed=seed)
        if params.converged:
            k_te = np.log(test["strike"].to_numpy() / F)
            w_te = params.total_variance(k_te)
            iv_te = np.sqrt(np.maximum(w_te, 0.0) / T)
        else:
            iv_te = np.full(len(test), np.nan)
        # PCHIP baseline on total variance
        from scipy.interpolate import PchipInterpolator
        order = np.argsort(k_tr)
        pchip = PchipInterpolator(k_tr[order], iv_tr[order] ** 2 * T, extrapolate=False)
        k_te = np.log(test["strike"].to_numpy() / F)
        w_p = pchip(k_te)
        iv_p = np.sqrt(np.maximum(w_p, 0.0) / T)
        for iv_f, iv_b, row in zip(iv_te, iv_p, test.itertuples(index=False), strict=False):
            obs = float(row.close)
            if obs <= 0:
                continue
            if np.isfinite(iv_f) and iv_f > 0:
                p = black76_price(float(row.forward), float(row.strike), float(row.T),
                                  config.RATE, float(iv_f), row.opt_type)
                svi_errs.append(abs(p - obs) / obs)
            if np.isfinite(iv_b) and iv_b > 0:
                p = black76_price(float(row.forward), float(row.strike), float(row.T),
                                  config.RATE, float(iv_b), row.opt_type)
                pchip_errs.append(abs(p - obs) / obs)
    svi_med = float(np.median(svi_errs)) if svi_errs else float("nan")
    pchip_med = float(np.median(pchip_errs)) if pchip_errs else float("nan")
    return svi_med, pchip_med


def _india_vix(raw_dir: Path, date: str) -> float | None:
    import datetime as dt
    d = dt.date.fromisoformat(date)
    path = vix_path(raw_dir, d)
    if not path.is_file():
        return None
    try:
        df = read_vix(path)
    except (OSError, ValueError):
        return None
    row = df[df["Index Name"].str.strip().str.lower() == "india vix"]
    if row.empty:
        return None
    val = pd.to_numeric(row["Closing Index Value"], errors="coerce").iloc[0]
    return float(val) if np.isfinite(val) else None


def snapshot_result(df: pd.DataFrame, symbol: str, date: str, raw_dir: Path):
    """Run the full pipeline for one (date, symbol). Returns (metrics, extras)."""
    snap = build_snapshot(df, symbol, date)
    rows = snap.rows
    n_rows = snap.n_rows
    n_after = len(rows)
    converged = rows[rows["iv_reason"] == "ok"].copy()
    n_conv = len(converged)

    solver_err = float(converged["reprice_error"].max()) if n_conv else None

    otm = select_otm(converged)
    if len(otm):
        otm["vega"] = _vega_column(otm)
    fits = fit_expiries(otm) if len(otm) else []
    surface = Surface(fits)

    # surface repricing error across all fitted options
    all_rel: list[float] = []
    all_abs: list[float] = []
    all_iv_err: list[float] = []
    rel_ge20: list[float] = []
    bucket_errs: dict[str, list[float]] = {"atm": [], "near": [], "mid": [], "far": []}
    for fit in fits:
        if fit.params is None:
            continue
        g = otm[otm["expiry"] == fit.expiry]
        errs = _surface_price_error(fit, g)
        obs = g["close"].to_numpy()
        k_abs = np.abs(np.log(g["strike"].to_numpy() / g["forward"].to_numpy()))
        for e, o, kk in zip(errs, obs, k_abs, strict=False):
            if not (np.isfinite(e) and o > 0):
                continue
            rel = e / o
            all_abs.append(e)
            all_rel.append(rel)
            if o >= 20.0:
                rel_ge20.append(rel)
            if kk < 0.02:
                bucket_errs["atm"].append(rel)
            elif kk < 0.05:
                bucket_errs["near"].append(rel)
            elif kk < 0.10:
                bucket_errs["mid"].append(rel)
            else:
                bucket_errs["far"].append(rel)
        k = np.log(g["strike"].to_numpy() / g["forward"].to_numpy())
        iv_fit = np.sqrt(np.maximum(fit.params.total_variance(k), 0.0) / fit.T)
        all_iv_err.extend(np.abs(iv_fit - g["iv"].to_numpy()).tolist())

    rel = np.array([r for r in all_rel if np.isfinite(r)])
    abspts = np.array([a for a in all_abs if np.isfinite(a)])
    iverr = np.array([x for x in all_iv_err if np.isfinite(x)])

    hold_svi, hold_pchip = _holdout_errors(otm) if len(otm) else (float("nan"), float("nan"))

    butterfly = butterfly_violations(fits)
    calendar = calendar_violations(fits)

    atm_iv_30d = None
    if surface.fits:
        val = surface.iv(0.0, 30.0 / config.DAYS_PER_YEAR)
        v = float(np.asarray(val).ravel()[0])
        if np.isfinite(v) and v > 0:
            atm_iv_30d = v

    vix = _india_vix(raw_dir, date)

    metrics = {
        "date": date,
        "symbol": symbol,
        "n_rows": int(n_rows),
        "n_after_filters": int(n_after),
        "n_iv_converged": int(n_conv),
        "drop_reasons": dict(sorted(snap.drop_reasons.items())),
        "solver_roundtrip_max_abs_price_error": _none(solver_err),
        "svi_median_abs_rel_error": _none(float(np.median(rel)) if rel.size else float("nan")),
        "svi_p90_abs_rel_error": _none(float(np.percentile(rel, 90)) if rel.size else float("nan")),
        "svi_median_abs_error_points": _none(
            float(np.median(abspts)) if abspts.size else float("nan")
        ),
        "svi_median_abs_iv_error_volpts": _none(
            float(np.median(iverr) * 100.0) if iverr.size else float("nan")
        ),
        "svi_median_abs_rel_error_ge20pts": _none(
            float(np.median(rel_ge20)) if rel_ge20 else float("nan")
        ),
        "svi_rel_error_by_moneyness": {
            name: _none(float(np.median(vals)) if vals else float("nan"))
            for name, vals in bucket_errs.items()
        },
        "holdout_median_abs_rel_error": _none(hold_svi),
        "pchip_holdout_median_abs_rel_error": _none(hold_pchip),
        "butterfly_violations": int(butterfly),
        "calendar_violations": int(calendar),
        "atm_iv_30d": _none(atm_iv_30d) if atm_iv_30d is not None else None,
        "india_vix": _none(vix) if vix is not None else None,
    }
    extras = {
        "snapshot": snap,
        "otm": otm,
        "fits": fits,
        "surface": surface,
        "rel_errors": rel,
        "abs_errors": abspts,
        "iv_errors": iverr,
    }
    return metrics, extras


def _none(x):
    if x is None:
        return None
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return None
    return xf if math.isfinite(xf) else None


def list_raw_dates(raw_dir: Path) -> list[str]:
    dates = []
    for p in sorted(raw_dir.glob("BhavCopy_NSE_FO_0_0_0_*_F_0000.csv.zip")):
        name = p.name
        parts = name.split("_")
        ymd = parts[6]
        dates.append(f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}")
    return dates


def run_all(raw_dir: Path) -> tuple[dict, list]:
    """Process every cached raw session for both symbols. Returns (metrics, extras_list)."""
    dates = list_raw_dates(raw_dir)
    symbols: list[str] = []
    for symbol in config.SYMBOLS:
        symbols.append(symbol)
    snapshots = []
    extras_list = []
    for date in dates:
        path = raw_dir / f"BhavCopy_NSE_FO_0_0_0_{date.replace('-', '')}_F_0000.csv.zip"
        try:
            df = read_bhavcopy(path)
        except (OSError, ValueError):
            continue
        for symbol in symbols:
            try:
                metrics, extras = snapshot_result(df, symbol, date, raw_dir)
            except (ValueError, KeyError, ZeroDivisionError, np.linalg.LinAlgError):
                continue
            if metrics["n_rows"] == 0:
                continue
            snapshots.append(metrics)
            extras_list.append(extras)
    return {"snapshots": snapshots}, extras_list
