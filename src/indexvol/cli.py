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
    from .data import fetch_recent
    end = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    res = fetch_recent(end, args.sessions, DATA_RAW)
    print(f"downloaded {len(res['downloaded'])} sessions")
    if res["missing"]:
        print(f"missing (holiday/no file): {res['missing']}")
    if res["vix_missing"]:
        print(f"VIX missing: {res['vix_missing']}")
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
    from .report import generate_report
    generate_report(DATA_RAW, RESULTS, FIGS)
    print(f"wrote {RESULTS / 'metrics.json'} and figures in {FIGS}")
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
    p_report.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
