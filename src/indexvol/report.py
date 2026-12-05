"""Report: regeneration of results/ and docs/figures/ from cached raw data (fixed seeds).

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
    "constrained raw SVI per expiry, vega-weighted (Lee bound, butterfly and calendar "
    "penalties), total variance linear in T, no extrapolation"
)


def _med(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def _pooled(extras_list, symbol: str, key: str, liquid_only: bool = False) -> dict:
    """Pool per-point errors over every snapshot of ``symbol``."""
    out = {}
    for e in extras_list:
        if e["snapshot"].symbol != symbol:
            continue
        errs = {"svi": e["fit_errors"]} if key == "fit_errors" else e[key]
        for model, d in errs.items():
            acc = out.setdefault(model, {"rel": [], "pts": [], "volpts": []})
            keep = ~d["thin"] if liquid_only else np.ones(len(d["rel"]), dtype=bool)
            for m in acc:
                acc[m].append(d[m][keep])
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


def _gap_stats(snaps) -> dict:
    """|futures close / parity forward - 1| in bp over every expiry with both, all sessions."""
    g = np.array([abs(r["futures_gap_bp"]) for x in snaps for r in x["forwards"]
                  if r["futures_gap_bp"] is not None])
    if not g.size:
        return {"n": 0}
    return {"n": int(g.size), "median": float(np.median(g)),
            "p90": float(np.percentile(g, 90)), "max": float(g.max())}


def _method_counts(snaps) -> dict:
    out: dict[str, int] = {}
    for x in snaps:
        for r in x["forwards"]:
            out[r["method"]] = out.get(r["method"], 0) + 1
    return dict(sorted(out.items()))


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
            "holdout_pooled_liquid": _pooled(extras_list, sym, "holdout_errors", liquid_only=True),
            "expiries_thin": int(sum(f["n_thin"] for f in fits)),
            "butterfly_violations": int(sum(x["butterfly_violations"] for x in s)),
            "calendar_violations": int(sum(x["calendar_violations"] for x in s)),
            "sessions_with_butterfly": int(sum(x["butterfly_violations"] > 0 for x in s)),
            "sessions_with_calendar": int(sum(x["calendar_violations"] > 0 for x in s)),
            "futures_gap_abs_bp": _gap_stats(s),
            "forward_methods": _method_counts(s),
            "atm_iv_30d_missing": [x["date"] for x in s if x["atm_iv_30d"] is None],
            "price_fields": {k: int(sum(x["price_fields"][k] for x in s))
                             for k in s[0]["price_fields"]},
            "drop_reasons": {k: int(sum(x["drop_reasons"].get(k, 0) for x in s))
                             for k in sorted({r for x in s for r in x["drop_reasons"]})},
        }
    return per_symbol


def attach_realised_vol(metrics: dict) -> None:
    """Trailing 20-session realised vol of the index close, per symbol, onto each snapshot."""
    from .factors import realised_vol
    for sym in config.SYMBOLS:
        s = [x for x in metrics["snapshots"] if x["symbol"] == sym and x["index_close"]]
        rv = realised_vol([x["date"] for x in s], [x["index_close"] for x in s])
        for x in s:
            x["realised_vol_20d"] = rv.get(x["date"])


def vix_comparison(metrics: dict) -> dict:
    """India VIX against our VIX-style replica and the 30-day ATM vol (NIFTY), in vol points.

    Daily changes are taken only between consecutive sessions where both values exist."""
    rows = sorted([x for x in metrics["snapshots"] if x["symbol"] == "NIFTY"],
                  key=lambda x: x["date"])
    vix = np.array([np.nan if x.get("india_vix") is None else x["india_vix"] for x in rows])
    out = {"sessions_with_vix": int(np.isfinite(vix).sum())}
    for key, get in (("replica", lambda x: (x.get("vix_replica") or {}).get("vix_replica")),
                     ("atm_30d", lambda x: x.get("atm_iv_30d"))):
        mine = np.array([np.nan if get(x) is None else get(x) * 100 for x in rows])
        both = np.isfinite(vix) & np.isfinite(mine)
        if not both.any():
            out[key] = {"n": 0}
            continue
        diff = (vix - mine)[both]
        dv, dm = np.diff(vix), np.diff(mine)
        ok = np.isfinite(dv) & np.isfinite(dm)
        out[key] = {
            "n": int(both.sum()),
            "median_vix_minus_this_volpts": float(np.median(diff)),
            "median_abs_diff_volpts": float(np.median(np.abs(diff))),
            "n_daily_changes": int(ok.sum()),
            "corr_daily_changes": float(np.corrcoef(dv[ok], dm[ok])[0, 1]) if ok.sum() > 2
            else None,
        }
    return out


def out_of_sample(path: Path) -> dict | None:
    """Reporting-half numbers from `indexvol compare` (run it before the report), if present and
    for the same window and model."""
    if not path.is_file():
        return None
    c = json.loads(path.read_text())
    if (c["window"] != {"start": config.REPORT_START, "end": config.REPORT_END}
            or c["decision"]["chosen"] != config.SURFACE_MODEL):
        return None
    rep = c["reporting"]["ALL"]
    return {"from": c["reporting_dates"][0], "to": c["reporting_dates"][1],
            "sessions": c["reporting_dates"][2], "n": rep["pchip"]["n"],
            "svi_volpts": rep[config.SURFACE_MODEL]["median_volpts"],
            "raw_svi_volpts": rep["raw_svi"]["median_volpts"],
            "raw_svi_butterfly": rep["raw_svi"]["butterfly"],
            "pchip_volpts": rep["pchip"]["median_volpts"]}


def _pct(x, nd=2) -> str:
    return "-" if x is None else f"{x * 100:.{nd}f}%"


def _num(x, nd=2) -> str:
    return "-" if x is None else f"{x:.{nd}f}"


def results_block(metrics: dict) -> str:
    st = metrics["summary"]
    lines = []
    dates = sorted({s["date"] for s in metrics["snapshots"]})
    lines.append(f"Sessions: {len(dates)} trading days, {dates[0]} to {dates[-1]}, both symbols. "
                 f"Model: {MODEL_DESCRIPTION}; chosen on the first half of the sessions by a rule "
                 "written after seeing results on an earlier 2025 sample (not pre-registered), "
                 "see `results/MODEL_COMPARISON.md`.")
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
    row(f"held-out, liquid expiries only (median OTM volume >= {config.THIN_MEDIAN_VOLUME} lots): "
        "SVI / PCHIP vol pts",
        lambda x: f"{_num(x['holdout_pooled_liquid']['svi']['median_volpts'], 3)} / "
                  f"{_num(x['holdout_pooled_liquid']['pchip']['median_volpts'], 3)} "
                  f"(n={x['holdout_pooled_liquid']['svi']['n']})")
    row("fitted expiries flagged thin (kept in all other rows)",
        lambda x: f"{x['expiries_thin']} of {x['expiries_fitted']}")
    row("butterfly violations (grid points, all sessions)",
        lambda x: f"{x['butterfly_violations']} ({x['sessions_with_butterfly']} sessions)")
    row("calendar violations, every pair of expiries (grid points)",
        lambda x: f"{x['calendar_violations']} ({x['sessions_with_calendar']} sessions)")
    row("fits ending on a parameter bound", lambda x: str(x["fits_on_bound"]))
    row("parity forward vs futures close, abs gap median / p90 / max",
        lambda x: f"{_num(x['futures_gap_abs_bp'].get('median'), 1)} / "
                  f"{_num(x['futures_gap_abs_bp'].get('p90'), 1)} / "
                  f"{_num(x['futures_gap_abs_bp'].get('max'), 1)} bp "
                  f"(n={x['futures_gap_abs_bp']['n']})")
    lines.append("")
    lines.append("Errors are medians over all points pooled across sessions, measured against the "
                 "exchange close price (the data has no bid/ask, so there is no mid). Held-out: "
                 "every fourth strike of each expiry is removed, the smiles are refitted on the "
                 "rest, and both models are scored on the same held-out strikes.")
    oos = metrics.get("out_of_sample")
    if oos:
        lines.append("")
        lines.append(
            f"Out of sample: on the last {oos['sessions']} sessions "
            f"({oos['from']} to {oos['to']}), after the model was chosen on the first half, "
            f"held-out error is "
            f"{oos['svi_volpts']:.3f} vol pts for the chosen SVI, {oos['raw_svi_volpts']:.3f} for "
            f"unconstrained SVI ({oos['raw_svi_butterfly']} butterfly violations) and "
            f"{oos['pchip_volpts']:.3f} for PCHIP (both symbols, {oos['n']} held-out strikes).")
    vc = metrics.get("vix_comparison") or {}
    if (vc.get("replica") or {}).get("n"):
        r, a = vc["replica"], vc["atm_30d"]
        lines.append("")
        lines.append(
            f"India VIX against this repo (NIFTY, {r['n']} sessions): VIX minus the 30-day ATM "
            f"implied vol is {a['median_vix_minus_this_volpts']:+.2f} vol pts (median); VIX minus "
            f"a replica of NSE's VIX method run on close prices is "
            f"{r['median_vix_minus_this_volpts']:+.2f} vol pts (median absolute gap "
            f"{r['median_abs_diff_volpts']:.2f}; correlation of daily changes "
            f"{r['corr_daily_changes']:.2f}).")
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
    attach_realised_vol(metrics)
    metrics["summary"] = summarise(metrics, extras_list)
    metrics["vix_comparison"] = vix_comparison(metrics)
    metrics["out_of_sample"] = out_of_sample(results_dir / "model_comparison.json")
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
