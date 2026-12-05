"""Metric pipeline for one snapshot: clean -> forwards -> OTM -> smiles -> diagnostics.

All numbers reported come from this module running on raw bhavcopy files. Errors are kept apart:
  - solver round trip: invert the close to an IV, reprice (near zero by construction);
  - fit error: price from the fitted smile at each observed OTM strike vs the observed close;
  - holdout error: strikes left out of the fit, priced from smiles fitted without them.
There is no bid/ask in the data, so every error is against the close price, never a mid.
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .arbitrage import butterfly_violations, calendar_violations
from .clean import build_snapshot
from .data import bhavcopy_path, read_bhavcopy, read_vix, vix_path
from .factors import surface_factors
from .greeks import contract_greeks
from .pricing import black76_greeks_arr, black76_price
from .surface import Surface, fit_model

logger = logging.getLogger(__name__)

MONEYNESS_BUCKETS = (("atm", 0.0, 0.02), ("near", 0.02, 0.05), ("mid", 0.05, 0.10),
                     ("far", 0.10, np.inf))
HOLDOUT_EVERY = 4  # hold out every fourth strike (indices 3, 7, 11, ...) of each expiry


def vega_column(rows: pd.DataFrame, rate: float) -> np.ndarray:
    return black76_greeks_arr(rows["forward"], rows["strike"], rows["T"], rate, rows["iv"],
                              (rows["opt_type"] == "C").to_numpy())["vega"]


def select_otm(rows: pd.DataFrame) -> pd.DataFrame:
    """OTM options only: puts at or below forward, calls at or above forward."""
    return rows[
        ((rows["opt_type"] == "P") & (rows["strike"] <= rows["forward"]))
        | ((rows["opt_type"] == "C") & (rows["strike"] >= rows["forward"]))
    ].copy()


def _price(rows: pd.DataFrame, iv, rate: float) -> np.ndarray:
    iv = np.asarray(iv, dtype=float)
    good = np.isfinite(iv) & (iv > 0)
    F, K, T = (rows[c].to_numpy(dtype=float) for c in ("forward", "strike", "T"))
    sig = np.where(good, iv, np.nan)
    call = black76_price(F, K, T, rate, sig, "C")
    put = black76_price(F, K, T, rate, sig, "P")
    return np.where((rows["opt_type"] == "C").to_numpy(), call, put)


def _errors(rows: pd.DataFrame, iv_model, rate: float, thin: bool = False) -> dict:
    """Per-row errors of a model IV against the observed close and the observed IV."""
    p = _price(rows, iv_model, rate)
    close = rows["close"].to_numpy(dtype=float)
    pts = np.abs(p - close)
    return {
        "pts": pts,
        "rel": pts / close,
        "volpts": np.abs(np.asarray(iv_model, dtype=float) - rows["iv"].to_numpy()) * 100.0,
        "k": np.log(rows["strike"].to_numpy() / rows["forward"].to_numpy()),
        "close": close,
        "T": rows["T"].to_numpy(dtype=float),
        "thin": np.full(len(rows), bool(thin)),
    }


def slice_iv(fit, k, model: str = "svi") -> np.ndarray:
    k = np.asarray(k, dtype=float)
    if model == "svi":
        if fit.params is None:
            return np.full(k.shape, np.nan)
        w = fit.params.total_variance(k)
    elif model == "pchip":
        if fit.pchip is None:
            return np.full(k.shape, np.nan)
        w = fit.pchip(k)
    else:
        raise ValueError(model)
    with np.errstate(invalid="ignore"):
        return np.sqrt(np.maximum(w, 0.0) / fit.T)


def fit_errors(fits, otm: pd.DataFrame, rate: float) -> dict:
    """In-sample errors of the fitted SVI slices at every observed OTM strike of fitted expiries."""
    parts = []
    for fit in fits:
        if fit.params is None:
            continue
        g = otm[otm["expiry"] == fit.expiry]
        k = np.log(g["strike"].to_numpy() / g["forward"].to_numpy())
        parts.append(_errors(g, slice_iv(fit, k, "svi"), rate, thin=fit.thin))
    return _concat(parts)


def _concat(parts):
    keys = ("pts", "rel", "volpts", "k", "close", "T", "thin")
    if not parts:
        return {k: np.array([], dtype=bool if k == "thin" else float) for k in keys}
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def split_holdout(otm: pd.DataFrame):
    """(train, test): every fourth strike of each expiry (one row per strike) is held out."""
    otm = otm[np.isfinite(otm["iv"]) & (otm["iv"] > 0)]
    train_parts, test_parts = [], []
    for _, g in otm.groupby("expiry", sort=True):
        g = g.sort_values(["strike", "opt_type"], kind="mergesort")
        g = g.drop_duplicates("strike", keep="first").reset_index(drop=True)
        held = np.zeros(len(g), dtype=bool)
        held[HOLDOUT_EVERY - 1::HOLDOUT_EVERY] = True
        train_parts.append(g[~held])
        test_parts.append(g[held])
    if not train_parts:
        return otm.iloc[:0], otm.iloc[:0]
    return pd.concat(train_parts), pd.concat(test_parts)


def holdout_errors(otm: pd.DataFrame, rate: float, model: str | None = None,
                   models=("svi", "pchip"), **fit_kwargs) -> dict:
    """Leave out every fourth strike of each expiry, refit every model on the rest, and score the
    held-out strikes. Only points that every model can price are kept, so all models are scored
    on exactly the same set."""
    train, test = split_holdout(otm)
    if train.empty:
        return {m: _concat([]) for m in models}
    fits = {f.expiry: f for f in fit_model(train, model, **fit_kwargs)}
    # thinness judged on all of the expiry's OTM strikes, not just the training ones
    med_vol = otm.groupby("expiry")["volume"].median() if "volume" in otm else None
    per_model = {m: [] for m in models}
    for expiry, g in test.groupby("expiry", sort=True):
        fit = fits.get(expiry)
        if fit is None or fit.params is None:
            continue  # only expiries where SVI is fitted, so every model sees the same expiries
        k = np.log(g["strike"].to_numpy() / g["forward"].to_numpy())
        ivs = {m: slice_iv(fit, k, m) for m in models}
        common = np.all([np.isfinite(v) & (v > 0) for v in ivs.values()], axis=0)
        if not common.any():
            continue
        thin = med_vol is not None and float(med_vol[expiry]) < config.THIN_MEDIAN_VOLUME
        for m in models:
            per_model[m].append(_errors(g[common], ivs[m][common], rate, thin=thin))
    return {m: _concat(parts) for m, parts in per_model.items()}


def india_vix(raw_dir: Path, date: str) -> float | None:
    path = vix_path(raw_dir, dt.date.fromisoformat(date))
    if not path.is_file():
        return None
    df = read_vix(path)
    row = df[df["Index Name"].str.strip().str.lower() == "india vix"]
    if row.empty:
        return None
    val = pd.to_numeric(row["Closing Index Value"], errors="coerce").iloc[0]
    return float(val) if np.isfinite(val) else None


def _med(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if x.size else None


def _pct(x, q):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def _error_summary(e: dict) -> dict:
    absk = np.abs(e["k"])
    out = {
        "n": int(np.isfinite(e["rel"]).sum()),
        "median_rel": _med(e["rel"]),
        "p90_rel": _pct(e["rel"], 90),
        "median_pts": _med(e["pts"]),
        "median_volpts": _med(e["volpts"]),
        "median_rel_close_ge20": _med(e["rel"][e["close"] >= 20.0]) if e["rel"].size else None,
        "median_rel_by_moneyness": {
            name: _med(e["rel"][(absk >= lo) & (absk < hi)]) if e["rel"].size else None
            for name, lo, hi in MONEYNESS_BUCKETS
        },
    }
    return out


def _fit_summary(fits) -> dict:
    fitted = [f for f in fits if f.params is not None]
    bound_counts: dict[str, int] = {}
    for f in fitted:
        for name in f.params.on_bound:
            bound_counts[name] = bound_counts.get(name, 0) + 1
    statuses: dict[str, int] = {}
    for f in fits:
        if f.params is None:
            statuses[f.status] = statuses.get(f.status, 0) + 1
    return {
        "n_expiries": len(fits),
        "n_fitted": len(fitted),
        "not_fitted": dict(sorted(statuses.items())),
        "n_on_bound": int(sum(1 for f in fitted if f.params.on_bound)),
        "on_bound_counts": dict(sorted(bound_counts.items())),
        "n_thin": int(sum(1 for f in fitted if f.thin)),
        "max_wing_slope": max((f.params.wing_slope for f in fitted), default=None),
        "n_lee_breach": int(sum(1 for f in fitted if f.params.wing_slope > 2.0 + 1e-9)),
    }


def price_field_checks(df: pd.DataFrame, symbol: str) -> dict:
    """What the close price is, measured on the file itself (NSE's method is not documented here).

    Counts, over the symbol's option rows: zero-volume rows whose close equals the previous day's
    close (a stale carry-over), and traded rows whose close equals the settlement price or the
    last traded price.
    """
    sub = df[(df["FinInstrmTp"] == "IDO") & (df["TckrSymb"] == symbol)]
    num = {c: pd.to_numeric(sub[c], errors="coerce")
           for c in ("ClsPric", "SttlmPric", "LastPric", "PrvsClsgPric", "TtlTradgVol")}
    traded = num["TtlTradgVol"] > 0
    return {
        "zero_volume_rows": int((~traded).sum()),
        "zero_volume_close_eq_prev_close": int((num["ClsPric"] == num["PrvsClsgPric"])[~traded]
                                               .sum()),
        "traded_rows": int(traded.sum()),
        "traded_close_eq_settle": int((num["ClsPric"] == num["SttlmPric"])[traded].sum()),
        "traded_close_eq_last": int((num["ClsPric"] == num["LastPric"])[traded].sum()),
    }


def snapshot_result(df: pd.DataFrame, symbol: str, date: str, raw_dir: Path,
                    rate: float | None = None, model: str | None = None, holdout: bool = True,
                    **fit_kwargs):
    """Run the full pipeline for one (date, symbol). Returns (metrics, extras)."""
    snap = build_snapshot(df, symbol, date, rate=rate)
    rate = snap.rate
    rows = snap.rows
    converged = rows[rows["iv_reason"] == "ok"].copy()
    otm = select_otm(converged)
    if len(otm):
        otm["vega"] = vega_column(otm, rate)
    model = model or config.SURFACE_MODEL
    fits = fit_model(otm, model, **fit_kwargs) if len(otm) else []
    surface = Surface(fits)

    fe = fit_errors(fits, otm, rate)
    ho = holdout_errors(otm, rate, model=model, **fit_kwargs) if holdout and len(otm) else {}

    atm_iv_30d = None
    if surface.fits:
        v = float(np.asarray(surface.iv(0.0, 30.0 / config.DAYS_PER_YEAR)).ravel()[0])
        atm_iv_30d = v if np.isfinite(v) and v > 0 else None

    gaps = [r["futures_gap_bp"] for r in snap.forward_table if r["futures_gap_bp"] is not None]
    metrics = {
        "date": date,
        "symbol": symbol,
        "rate": rate,
        "model": model,
        "n_rows": int(snap.n_rows),
        "n_after_filters": int(len(rows)),
        "n_iv_converged": int(len(converged)),
        "n_iv_converged_otm": int(len(otm)),
        "drop_reasons": dict(sorted(snap.drop_reasons.items())),
        "price_fields": price_field_checks(df, symbol),
        "forwards": snap.forward_table,
        "futures_gap_bp_median": _med(gaps),
        "solver_roundtrip_max_abs_price_error":
            float(converged["reprice_error"].max()) if len(converged) else None,
        "fits": _fit_summary(fits),
        "fit_error": _error_summary(fe),
        "holdout": {m: _error_summary(e) for m, e in ho.items()},
        "holdout_liquid": {m: _error_summary({k: v[~e["thin"]] for k, v in e.items()})
                           for m, e in ho.items()},
        "butterfly_violations": int(butterfly_violations(fits)),
        "calendar_violations": int(calendar_violations(fits)),
        "atm_iv_30d": atm_iv_30d,
        "factors": surface_factors(surface),
        "index_close": float(np.median(snap.rows["underlying"])) if len(snap.rows) else None,
        "india_vix": india_vix(raw_dir, date),
    }
    extras = {"snapshot": snap, "otm": otm, "fits": fits, "surface": surface,
              "fit_errors": fe, "holdout_errors": ho}
    return clean_floats(metrics), extras


def clean_floats(obj):
    """Recursively turn numpy scalars into Python numbers and non-finite floats into None."""
    if isinstance(obj, dict):
        return {k: clean_floats(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_floats(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        return x if math.isfinite(x) else None
    return obj


def list_raw_dates(raw_dir: Path, start: str | None = None, end: str | None = None) -> list[str]:
    dates = []
    for p in sorted(raw_dir.glob("BhavCopy_NSE_FO_0_0_0_*_F_0000.csv.zip")):
        ymd = p.name.split("_")[6]
        d = f"{ymd[:4]}-{ymd[4:6]}-{ymd[6:8]}"
        if (start is None or d >= start) and (end is None or d <= end):
            dates.append(d)
    return dates


def contract_greeks_table(extras) -> pd.DataFrame:
    """Per-contract Greeks for the OTM rows of one snapshot (the rows that are fitted)."""
    snap = extras["snapshot"]
    otm = extras["otm"]
    if otm.empty:
        return pd.DataFrame()
    g = contract_greeks(otm, snap.rate)
    cols = ["expiry", "strike", "opt_type", "close", "volume", "forward", "T", "iv",
            "delta", "gamma", "vega_per_volpt", "theta_per_day"]
    return g[cols].sort_values(["expiry", "strike"]).reset_index(drop=True)


def process_date(raw_dir: Path, date: str, model: str | None = None,
                 sessions: list[str] | None = None, **fit_kwargs):
    """All symbols for one date. Returns (snapshots, extras, failures); never raises."""
    snapshots, extras, failures = [], [], []
    path = bhavcopy_path(raw_dir, dt.date.fromisoformat(date))
    try:
        df = read_bhavcopy(path)
    except Exception as exc:  # noqa: BLE001 - recorded in the output, not swallowed
        failures.append({"date": date, "symbol": None, "stage": "read",
                         "error": f"{type(exc).__name__}: {exc}"})
        logger.error("failed to read %s: %s", path, exc)
        return snapshots, extras, failures
    for symbol in config.SYMBOLS:
        try:
            m, ex = snapshot_result(df, symbol, date, raw_dir, model=model, **fit_kwargs)
        except Exception as exc:  # noqa: BLE001 - recorded in the output, not swallowed
            failures.append({"date": date, "symbol": symbol, "stage": "snapshot",
                             "error": f"{type(exc).__name__}: {exc}",
                             "traceback": traceback.format_exc(limit=3)})
            logger.error("snapshot %s %s failed: %s", date, symbol, exc)
            continue
        if symbol == "NIFTY":
            from .vix import vix_replica
            m["vix_replica"] = clean_floats(vix_replica(df, date, symbol, sessions=sessions))
        if m["n_rows"] == 0:
            failures.append({"date": date, "symbol": symbol, "stage": "snapshot",
                             "error": "no IDO rows for symbol"})
            continue
        snapshots.append(m)
        extras.append(ex)
    return snapshots, extras, failures


def run_all(raw_dir: Path, start: str | None = None, end: str | None = None,
            processes: int = 1, model: str | None = None, **fit_kwargs) -> tuple[dict, list]:
    """Process every cached session in [start, end] for both symbols.

    Returns ({"snapshots": [...], "failures": [...]}, extras_list). Failures are recorded, logged
    and returned; they are never skipped silently.
    """
    dates = list_raw_dates(raw_dir, start, end)
    sessions = list_raw_dates(raw_dir)  # every known trading date, for the VIX roll rule
    results = []
    if processes > 1 and len(dates) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=processes) as pool:
            futs = [pool.submit(process_date, raw_dir, d, model, sessions, **fit_kwargs)
                    for d in dates]
            results = [f.result() for f in futs]  # in date order, deterministic
    else:
        results = [process_date(raw_dir, d, model, sessions, **fit_kwargs) for d in dates]
    snapshots, extras_list, failures = [], [], []
    for s, e, f in results:
        snapshots.extend(s)
        extras_list.extend(e)
        failures.extend(f)
    return {"snapshots": snapshots, "failures": failures}, extras_list
