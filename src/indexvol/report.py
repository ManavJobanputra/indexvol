"""Report: deterministic regeneration of results/ and docs/figures/ from cached raw data.

Everything written here is computed from ``data/raw/`` by the code in this package. The README
results block is generated from the same ``metrics.json`` that is written to ``results/``.
"""

from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import numpy as np

from . import config
from .metrics import clean_floats, contract_greeks_table, run_all

MODEL_DESCRIPTION = (
    "constrained raw SVI per expiry (Lee bound, butterfly and calendar penalties), "
    "total variance linear in T, no extrapolation"
)


def _med(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def _pooled(extras_list, symbol: str, key: str) -> dict:
    """Pool per-point errors over every snapshot of ``symbol``."""
    out = {}
    for e in extras_list:
        if e["snapshot"].symbol != symbol:
            continue
        errs = {"svi": e["fit_errors"]} if key == "fit_errors" else e[key]
        for model, d in errs.items():
            acc = out.setdefault(model, {"rel": [], "pts": [], "volpts": []})
            for m in acc:
                acc[m].append(d[m])
    res = {}
    for model, acc in out.items():
        rel, pts, vp = (np.concatenate(acc[m]) if acc[m] else np.array([])
                        for m in ("rel", "pts", "volpts"))
        res[model] = {
            "n": int(rel.size),
            "median_rel": float(np.median(rel)) if rel.size else None,
            "p90_rel": float(np.percentile(rel, 90)) if rel.size else None,
            "median_pts": float(np.median(pts)) if pts.size else None,
            "median_volpts": float(np.median(vp)) if vp.size else None,
        }
    return res


def summarise(metrics: dict, extras_list) -> dict:
    per_symbol = {}
    for sym in config.SYMBOLS:
        s = [x for x in metrics["snapshots"] if x["symbol"] == sym]
        if not s:
            per_symbol[sym] = None
            continue
        conv = [x["n_iv_converged"] for x in s]
        otm = [x["n_iv_converged_otm"] for x in s]
        fits = [x["fits"] for x in s]
        per_symbol[sym] = {
            "sessions": len(s),
            "first_date": min(x["date"] for x in s),
            "last_date": max(x["date"] for x in s),
            "rows_median": int(np.median([x["n_rows"] for x in s])),
            "converged_min": int(min(conv)), "converged_median": int(np.median(conv)),
            "converged_max": int(max(conv)),
            "converged_otm_min": int(min(otm)), "converged_otm_median": int(np.median(otm)),
            "converged_otm_max": int(max(otm)),
            "expiries": int(sum(f["n_expiries"] for f in fits)),
            "expiries_fitted": int(sum(f["n_fitted"] for f in fits)),
            "expiries_too_few_points": int(sum(f["not_fitted"].get("too_few_points", 0)
                                               for f in fits)),
            "fits_on_bound": int(sum(f["n_on_bound"] for f in fits)),
            "fits_lee_breach": int(sum(f["n_lee_breach"] for f in fits)),
            "fit_error_pooled": _pooled(extras_list, sym, "fit_errors").get("svi"),
            "holdout_pooled": _pooled(extras_list, sym, "holdout_errors"),
            "butterfly_violations": int(sum(x["butterfly_violations"] for x in s)),
            "calendar_violations": int(sum(x["calendar_violations"] for x in s)),
            "sessions_with_butterfly": int(sum(x["butterfly_violations"] > 0 for x in s)),
            "sessions_with_calendar": int(sum(x["calendar_violations"] > 0 for x in s)),
            "futures_gap_bp_median": _med([x["futures_gap_bp_median"] for x in s]),
            "atm_iv_30d_missing": [x["date"] for x in s if x["atm_iv_30d"] is None],
            "price_fields": {k: int(sum(x["price_fields"][k] for x in s))
                             for k in s[0]["price_fields"]},
            "drop_reasons": {k: int(sum(x["drop_reasons"].get(k, 0) for x in s))
                             for k in sorted({r for x in s for r in x["drop_reasons"]})},
        }
    return per_symbol


def _pct(x, nd=2) -> str:
    return "-" if x is None else f"{x * 100:.{nd}f}%"


def _num(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def results_block(metrics: dict) -> str:
    st = metrics["summary"]
    lines = []
    dates = sorted({s["date"] for s in metrics["snapshots"]})
    lines.append(f"Sessions: {len(dates)} trading days, {dates[0]} to {dates[-1]}, both symbols. "
                 f"Model: {MODEL_DESCRIPTION}.")
    lines.append("")
    lines.append("| | NIFTY | BANKNIFTY |")
    lines.append("|---|---|---|")
    syms = [s for s in config.SYMBOLS if st.get(s)]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(st[s]) for s in syms) + " |")

    row("option rows per session (median)", lambda x: str(x["rows_median"]))
    row("IVs solved per session, min / median / max",
        lambda x: f"{x['converged_min']} / {x['converged_median']} / {x['converged_max']}")
    row("of which OTM and fitted, median", lambda x: str(x["converged_otm_median"]))
    row("expiries fitted / seen (fewer than "
        f"{config.MIN_STRIKES_FOR_SVI} strikes: not fitted)",
        lambda x: f"{x['expiries_fitted']} / {x['expiries']}")
    row("SVI fit error vs close, median (in sample)",
        lambda x: f"{_pct(x['fit_error_pooled']['median_rel'])}, "
                  f"{_num(x['fit_error_pooled']['median_pts'])} pts, "
                  f"{_num(x['fit_error_pooled']['median_volpts'], 3)} vol pts")
    for model, label in (("svi", "SVI"), ("pchip", "PCHIP")):
        row(f"{label} held-out strikes, median",
            lambda x, m=model: (
                f"{_pct(x['holdout_pooled'][m]['median_rel'])}, "
                f"{_num(x['holdout_pooled'][m]['median_pts'])} pts, "
                f"{_num(x['holdout_pooled'][m]['median_volpts'], 3)} vol pts "
                f"(n={x['holdout_pooled'][m]['n']})") if m in x["holdout_pooled"] else "-")
    row("butterfly violations (grid points, all sessions)",
        lambda x: f"{x['butterfly_violations']} ({x['sessions_with_butterfly']} sessions)")
    row("calendar violations (grid points, all sessions)",
        lambda x: f"{x['calendar_violations']} ({x['sessions_with_calendar']} sessions)")
    row("fits ending on a parameter bound", lambda x: str(x["fits_on_bound"]))
    row("futures vs parity forward, median gap",
        lambda x: f"{_num(x['futures_gap_bp_median'], 1)} bp")
    lines.append("")
    lines.append("Errors are medians over all points pooled across sessions, measured against the "
                 "exchange close price (the data has no bid/ask, so there is no mid). Held-out: "
                 "every fourth strike of each expiry is removed, the smiles are refitted on the "
                 "rest, and both models are scored on the same held-out strikes.")
    sens = metrics.get("rate_sensitivity") or {}
    if any(v.get("n") for v in sens.values()):
        lines.append("")
        lines.append("Rate sensitivity of 30-day ATM implied vol to the assumed rate (+/-100 bp), "
                     "median over the sampled sessions:")
        lines.append("")
        lines.append("| symbol | sessions | base | -100 bp | +100 bp |")
        lines.append("|---|---|---|---|---|")
        for sym in config.SYMBOLS:
            v = sens.get(sym) or {}
            if not v.get("n"):
                continue
            lines.append(f"| {sym} | {v['n']} | {_pct(v['atm_iv_30d_base'])} | "
                         f"{v['shift_volpts_minus_100bp']:+.3f} vol pts | "
                         f"{v['shift_volpts_plus_100bp']:+.3f} vol pts |")
    return "\n".join(lines)


def summary_markdown(metrics: dict) -> str:
    lines = ["# IndexVol results by session", "",
             f"Generated by `indexvol report`. Python {metrics['python']}. "
             f"Window {metrics['window']['start']} to {metrics['window']['end']}.", "",
             "| date | symbol | rate | rows | solved | OTM | expiries fitted | fit med rel | "
             "fit med volpts | holdout SVI | holdout PCHIP | butterfly | calendar | "
             "30d ATM IV | India VIX |",
             "|" + "---|" * 15]
    for s in metrics["snapshots"]:
        h = s["holdout"]
        lines.append(
            f"| {s['date']} | {s['symbol']} | {_pct(s['rate'])} | {s['n_rows']} | "
            f"{s['n_iv_converged']} | {s['n_iv_converged_otm']} | "
            f"{s['fits']['n_fitted']}/{s['fits']['n_expiries']} | "
            f"{_pct(s['fit_error']['median_rel'])} | {_num(s['fit_error']['median_volpts'], 3)} | "
            f"{_pct((h.get('svi') or {}).get('median_rel'))} | "
            f"{_pct((h.get('pchip') or {}).get('median_rel'))} | "
            f"{s['butterfly_violations']} | {s['calendar_violations']} | "
            f"{_pct(s['atm_iv_30d'])} | {_num(s['india_vix'])} |")
    if metrics["failures"]:
        lines += ["", "## Failures", ""]
        lines += [f"- {f['date']} {f['symbol']}: {f['stage']}: {f['error']}"
                  for f in metrics["failures"]]
    lines.append("")
    return "\n".join(lines)


def inject_readme(readme_path: Path, block: str) -> None:
    begin, end = "<!-- BEGIN RESULTS -->", "<!-- END RESULTS -->"
    text = readme_path.read_text()
    if begin not in text or end not in text:
        raise ValueError(f"{readme_path} has no results markers")
    pre, rest = text.split(begin, 1)
    post = rest.split(end, 1)[1]
    readme_path.write_text(f"{pre}{begin}\n{block}\n{end}{post}")


def sensitivity_dates(dates: list[str]) -> list[str]:
    if len(dates) <= 3:
        return dates
    return [dates[0], dates[len(dates) // 2], dates[-1]]


def generate_report(raw_dir: Path, results_dir: Path, figs_dir: Path,
                    start: str | None = None, end: str | None = None,
                    processes: int | None = None, figures: bool = True) -> dict:
    start = start or config.REPORT_START
    end = end or config.REPORT_END
    processes = processes or max(1, min(8, os.cpu_count() or 1))
    results_dir.mkdir(parents=True, exist_ok=True)

    data, extras_list = run_all(raw_dir, start, end, processes=processes)
    if not data["snapshots"]:
        raise RuntimeError(f"no snapshots in {raw_dir} for {start}..{end}")
    for e in extras_list:
        e["metrics"] = next(s for s in data["snapshots"]
                            if (s["date"], s["symbol"]) == (e["snapshot"].date,
                                                            e["snapshot"].symbol))

    from .sensitivity import rate_sensitivity
    dates = sorted({s["date"] for s in data["snapshots"]})
    picks = sensitivity_dates(dates)
    metrics = {
        "generated_by": "indexvol report",
        "python": platform.python_version(),
        "window": {"start": start, "end": end},
        "model": MODEL_DESCRIPTION,
        "min_strikes_for_svi": config.MIN_STRIKES_FOR_SVI,
        "rate_schedule": [{"from": d, "rate": r, "source": src}
                          for d, r, src in config.RATE_SCHEDULE],
        "snapshots": data["snapshots"],
        "failures": data["failures"],
        "rate_sensitivity": {sym: rate_sensitivity(raw_dir, picks, sym)
                             for sym in config.SYMBOLS},
    }
    metrics["summary"] = summarise(metrics, extras_list)
    metrics = clean_floats(metrics)
    (results_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=1, allow_nan=False) + "\n")
    (results_dir / "SUMMARY.md").write_text(summary_markdown(metrics))

    # per-contract Greeks for the latest session of each symbol
    for path in results_dir.glob("greeks_*.csv"):
        path.unlink()
    for sym in config.SYMBOLS:
        latest = [e for e in extras_list if e["snapshot"].symbol == sym]
        if latest:
            e = max(latest, key=lambda x: x["snapshot"].date)
            contract_greeks_table(e).to_csv(
                results_dir / f"greeks_{sym.lower()}_{e['snapshot'].date}.csv",
                index=False, float_format="%.6g")

    inject_readme(results_dir.parent / "README.md", results_block(metrics))
    if figures:
        from .plots import write_figures
        write_figures(extras_list, metrics, figs_dir)
    if metrics["failures"]:
        print(f"WARNING: {len(metrics['failures'])} snapshot failures recorded in metrics.json")
    return metrics
