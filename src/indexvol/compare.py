"""Model comparison with a stated evaluation rule.

The rule was written after results of an earlier version on a 2025 sample had been seen (the model
in use then is one of the candidates), so it is not pre-registered. It does fix the split: models
are chosen on the first half of the 2026 sessions and only reported on the second half.

Sessions in the report window are split by date: the first half is the SELECTION set, the second
half the REPORTING set. On every snapshot, every fourth strike of each expiry is held out; each
model is refitted on the remaining strikes and scored on the held-out ones. Every model, and the
PCHIP baseline, is scored on exactly the same points.

Rule (applied on SELECTION only, by :func:`choose`): among arbitrage-checked models with zero
butterfly and zero calendar violations on full-data fits, pick the lowest pooled median absolute
implied-vol error (vol points) on held-out strikes. Ties within 0.005 vol points go to the model
with fewer parameters (SSVI before SVI), then to fewer fits on a bound. PCHIP is reported but never
chosen: it is not an arbitrage-checked surface.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np

from . import config
from .arbitrage import butterfly_violations, calendar_violations
from .clean import build_snapshot
from .data import bhavcopy_path, read_bhavcopy
from .metrics import _errors, list_raw_dates, select_otm, slice_iv, split_holdout, vega_column
from .surface import MODELS, fit_model

TIE_VOLPTS = 0.005
RULE = ("On the SELECTION sessions only: among arbitrage-checked models with zero butterfly and "
        "zero calendar violations on full-data fits, choose the lowest pooled median absolute "
        "implied-vol error (vol points) on held-out strikes; ties within 0.005 vol points go to "
        "fewer parameters (SSVI before SVI), then fewer fits on a bound. PCHIP is reported, "
        "never chosen.")


def split_sessions(dates: list[str]) -> tuple[list[str], list[str]]:
    dates = sorted(dates)
    half = len(dates) // 2
    return dates[:half], dates[half:]


def compare_snapshot(df, symbol: str, date: str, models=tuple(MODELS)) -> dict:
    snap = build_snapshot(df, symbol, date)
    otm = select_otm(snap.rows[snap.rows["iv_reason"] == "ok"])
    if otm.empty:
        return {}
    otm = otm.assign(vega=vega_column(otm, snap.rate))
    out = {"arb": {}, "points": {}}
    for m in models:  # full-data fits: arbitrage diagnostics and bound hits
        fits = fit_model(otm, m)
        fitted = [f for f in fits if f.params is not None]
        out["arb"][m] = {
            "butterfly": int(butterfly_violations(fits)),
            "calendar": int(calendar_violations(fits)),
            "n_fits": len(fitted),
            "on_bound": int(sum(bool(f.params.on_bound) for f in fitted)),
        }
    train, test = split_holdout(otm)
    held = {m: {f.expiry: f for f in fit_model(train, m)} for m in models}
    names = list(models) + ["pchip"]
    per = {n: [] for n in names}
    for expiry, g in test.groupby("expiry", sort=True):
        fs = [held[m].get(expiry) for m in models]
        if any(f is None or f.params is None for f in fs):
            continue
        k = np.log(g["strike"].to_numpy() / g["forward"].to_numpy())
        ivs = {m: slice_iv(f, k, "svi") for m, f in zip(models, fs, strict=True)}
        ivs["pchip"] = slice_iv(fs[0], k, "pchip")
        common = np.all([np.isfinite(v) & (v > 0) for v in ivs.values()], axis=0)
        if common.any():
            for n in names:
                per[n].append(_errors(g[common], ivs[n][common], snap.rate))
    out["points"] = {n: {key: np.concatenate([p[key] for p in parts]) if parts else np.array([])
                         for key in ("rel", "pts", "volpts")} for n, parts in per.items()}
    return out


def _job(raw_dir, date, models):
    df = read_bhavcopy(bhavcopy_path(raw_dir, dt.date.fromisoformat(date)))
    return {sym: compare_snapshot(df, sym, date, models) for sym in config.SYMBOLS}


def run_compare(raw_dir: Path, dates: list[str], models=tuple(MODELS), processes: int = 1):
    if processes > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=processes) as pool:
            res = list(pool.map(_job, [raw_dir] * len(dates), dates, [models] * len(dates)))
    else:
        res = [_job(raw_dir, d, models) for d in dates]
    names = list(models) + ["pchip"]
    table = {}
    for scope in (*config.SYMBOLS, "ALL"):
        syms = config.SYMBOLS if scope == "ALL" else (scope,)
        rows = {}
        for n in names:
            pts = [r[s]["points"][n] for r in res for s in syms if r.get(s)]
            rel, ptsx, vp = (np.concatenate([p[key] for p in pts]) if pts else np.array([])
                             for key in ("rel", "pts", "volpts"))
            row = {"n": int(vp.size),
                   "median_volpts": float(np.median(vp)) if vp.size else None,
                   "median_rel": float(np.median(rel)) if rel.size else None,
                   "median_pts": float(np.median(ptsx)) if ptsx.size else None,
                   "p90_volpts": float(np.percentile(vp, 90)) if vp.size else None}
            if n in models:
                arbs = [r[s]["arb"][n] for r in res for s in syms if r.get(s)]
                for key in ("butterfly", "calendar", "n_fits", "on_bound"):
                    row[key] = int(sum(a[key] for a in arbs))
            rows[n] = row
        table[scope] = rows
    return table


def choose(table: dict) -> dict:
    """Apply the rule to the SELECTION table (pooled over both symbols)."""
    rows = table["ALL"]
    eligible = [m for m in MODELS if m in rows and rows[m]["butterfly"] == 0
                and rows[m]["calendar"] == 0 and rows[m]["median_volpts"] is not None]
    if not eligible:
        return {"chosen": None, "eligible": [], "reason": "no model free of arbitrage violations"}
    best = min(rows[m]["median_volpts"] for m in eligible)
    tied = [m for m in eligible if rows[m]["median_volpts"] <= best + TIE_VOLPTS]
    tied.sort(key=lambda m: (MODELS[m]["kind"] != "ssvi", rows[m]["on_bound"],
                             rows[m]["median_volpts"]))
    return {"chosen": tied[0], "eligible": eligible, "tied": tied,
            "best_median_volpts": best}


def compare_report(raw_dir: Path, start: str, end: str, processes: int = 1) -> dict:
    dates = list_raw_dates(raw_dir, start, end)
    selection, reporting = split_sessions(dates)
    sel = run_compare(raw_dir, selection, processes=processes)
    decision = choose(sel)
    rep = run_compare(raw_dir, reporting, processes=processes)
    return {
        "window": {"start": start, "end": end},
        "selection_dates": [selection[0], selection[-1], len(selection)],
        "reporting_dates": [reporting[0], reporting[-1], len(reporting)],
        "rule": RULE,
        "decision": decision,
        "selection": sel,
        "reporting": rep,
    }


LABELS = {
    "raw_svi": "raw SVI (original, unconstrained)",
    "svi_vega": "constrained SVI, vega-weighted w",
    "svi_none": "constrained SVI, unweighted w",
    "svi_iv": "constrained SVI, IV residuals",
    "ssvi_vega": "SSVI, vega-weighted w",
    "ssvi_none": "SSVI, unweighted w",
    "ssvi_iv": "SSVI, IV residuals",
    "pchip": "PCHIP baseline (no arbitrage check)",
}


def markdown(res: dict) -> str:
    def f(x, nd=3, pct=False):
        if x is None:
            return "-"
        return f"{x * 100:.2f}%" if pct else f"{x:.{nd}f}"

    out = ["# Smile model comparison", "",
           f"Generated by `indexvol compare`. Window {res['window']['start']} to "
           f"{res['window']['end']}.", "",
           f"Rule: {res['rule']}", "",
           f"Selection sessions: {res['selection_dates'][0]} to {res['selection_dates'][1]} "
           f"({res['selection_dates'][2]}). Reporting sessions: {res['reporting_dates'][0]} to "
           f"{res['reporting_dates'][1]} ({res['reporting_dates'][2]}).", "",
           f"**Chosen on selection: `{res['decision']['chosen']}`.**", "",
           "Columns: held-out errors are medians over the identical held-out strikes; "
           "butterfly/calendar are violation counts of full-data fits on the check grids; "
           "'fits on a bound' counts per-expiry SVI fits that ended on a parameter bound; for "
           "SSVI, whose parameters are shared, each session's surface counts once.", ""]
    for part in ("selection", "reporting"):
        for scope, rows in res[part].items():
            out += [f"## {part}, {scope}", "",
                    "| model | held-out pts | median abs IV error (vol pts) | p90 (vol pts) | "
                    "median rel price error | median abs error (index pts) | butterfly | "
                    "calendar | fits | fits on a bound |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
            for m, r in rows.items():
                out.append(
                    f"| {LABELS.get(m, m)} | {r['n']} | {f(r['median_volpts'])} | "
                    f"{f(r['p90_volpts'])} | {f(r['median_rel'], pct=True)} | "
                    f"{f(r['median_pts'], 2)} | {r.get('butterfly', 'n/a')} | "
                    f"{r.get('calendar', 'n/a')} | {r.get('n_fits', '-')} | "
                    f"{r.get('on_bound', '-')} |")
            out.append("")
    return "\n".join(out)
