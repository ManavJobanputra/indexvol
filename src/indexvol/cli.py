"""Command-line interface: fetch, build, report."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from . import config

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGS = ROOT / "docs" / "figures"


def cmd_fetch(args) -> int:
    from .data import FetchBlocked, fetch_recent, staleness_warning
    today = dt.date.today()
    end = dt.date.fromisoformat(args.date) if args.date else today
    try:
        res = fetch_recent(end, args.sessions, DATA_RAW)
    except FetchBlocked as exc:
        print(f"NSE refused the download ({exc}); stopping. Nothing was retried around it.")
        return 2
    print(f"sessions: {len(res['downloaded'])} ({res['first']} to {res['last']})")
    if res["missing"]:
        print(f"weekdays with no file (holidays): {res['missing']}")
    if res["vix_missing"]:
        print(f"VIX missing: {res['vix_missing']}")
    warn = staleness_warning(res["last"], today)
    if warn:
        print(warn)
    return 0


def _process(raw_dir: Path):
    from .metrics import run_all
    return run_all(raw_dir)


def cmd_build(args) -> int:
    from .data import read_bhavcopy
    from .metrics import list_raw_dates, snapshot_result
    date = args.date
    if not date:
        dates = list_raw_dates(DATA_RAW)
        if not dates:
            print("no raw files")
            return 1
        date = dates[-1]
    path = DATA_RAW / f"BhavCopy_NSE_FO_0_0_0_{date.replace('-', '')}_F_0000.csv.zip"
    if not path.is_file():
        print(f"no raw file for {date}")
        return 1
    df = read_bhavcopy(path)
    for symbol in config.SYMBOLS:
        m, _ = snapshot_result(df, symbol, date, DATA_RAW)
        print(json.dumps(m, indent=2, default=str))
    return 0


def cmd_report(args) -> int:
    import time

    from .report import generate_report
    t0 = time.time()
    m = generate_report(DATA_RAW, RESULTS, FIGS, start=args.start, end=args.end,
                        processes=args.processes, figures=not args.no_figures)
    dates = sorted({s["date"] for s in m["snapshots"]})
    print(f"{len(dates)} sessions {dates[0]}..{dates[-1]}, {len(m['failures'])} failures, "
          f"{time.time() - t0:.0f} s; wrote {RESULTS / 'metrics.json'} and {FIGS}")
    return 1 if m["failures"] else 0


def cmd_compare(args) -> int:
    import os

    from .compare import compare_report, markdown
    from .metrics import clean_floats
    start, end = args.start or config.REPORT_START, args.end or config.REPORT_END
    res = clean_floats(compare_report(DATA_RAW, start, end,
                                      processes=args.processes or min(8, os.cpu_count() or 1)))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "model_comparison.json").write_text(json.dumps(res, indent=1) + "\n")
    (RESULTS / "MODEL_COMPARISON.md").write_text(markdown(res))
    print(markdown(res))
    chosen = res["decision"]["chosen"]
    if chosen != config.SURFACE_MODEL:
        print(f"NOTE: the rule picks {chosen}; config.SURFACE_MODEL is {config.SURFACE_MODEL}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="indexvol", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="download recent NSE bhavcopy sessions")
    p_fetch.add_argument("--date", help="last date YYYY-MM-DD (default today)")
    p_fetch.add_argument("--sessions", type=int, default=20)
    p_fetch.set_defaults(func=cmd_fetch)

    p_build = sub.add_parser("build", help="clean and price one snapshot")
    p_build.add_argument("--date", help="trade date YYYY-MM-DD")
    p_build.set_defaults(func=cmd_build)

    p_report = sub.add_parser("report", help="regenerate results from cached raw data")
    p_report.add_argument("--start", help="first trade date (default config.REPORT_START)")
    p_report.add_argument("--end", help="last trade date (default config.REPORT_END)")
    p_report.add_argument("--processes", type=int, help="worker processes (default: cores, max 8)")
    p_report.add_argument("--no-figures", action="store_true", help="skip figure generation")
    p_report.set_defaults(func=cmd_report)

    p_cmp = sub.add_parser(
        "compare", help="model comparison: choose on the first half of sessions, report the rest")
    p_cmp.add_argument("--start")
    p_cmp.add_argument("--end")
    p_cmp.add_argument("--processes", type=int)
    p_cmp.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
