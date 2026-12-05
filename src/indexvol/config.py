"""Configuration constants.

The discount rate is a modelling assumption: NSE end-of-day bhavcopy data does not ship a
risk-free curve. We use the RBI policy repo rate in force on each trade date, applied as a
continuously-compounded rate. Every rate change below was checked on rbi.org.in; each one was
announced during Indian market hours "with immediate effect", so it applies from the announcement
date's close onwards.
"""

from __future__ import annotations

import datetime as dt

# (first trade date the rate applies to, annual rate, source)
RATE_SCHEDULE: tuple[tuple[str, float, str], ...] = (
    ("2025-06-06", 0.0550, "RBI Governor's Statement 6 Jun 2025: repo cut 50 bp to 5.50%"),
    ("2025-12-05", 0.0525, "RBI Governor's Statement 5 Dec 2025: repo cut 25 bp to 5.25%"),
    ("2026-10-07", 0.0550, "RBI Governor's Statement 7 Oct 2026 (prid=63744): +25 bp to 5.50%"),
    ("2026-12-04", 0.0600, "RBI Governor's Statement 4 Dec 2026 (prid=64117): +50 bp to 6.00%"),
)


def _as_date(date) -> dt.date:
    if isinstance(date, dt.date):
        return date
    return dt.date.fromisoformat(str(date)[:10])


def rate_entry(date) -> tuple[str, float, str]:
    """Schedule entry in force on ``date``. Raises if the date precedes the schedule."""
    d = _as_date(date)
    current = None
    for entry in RATE_SCHEDULE:
        if dt.date.fromisoformat(entry[0]) <= d:
            current = entry
    if current is None:
        raise ValueError(f"no rate in RATE_SCHEDULE for {d}; extend config.RATE_SCHEDULE")
    return current


def rate_for(date) -> float:
    """RBI repo rate (decimal) in force on trade date ``date``."""
    return rate_entry(date)[1]


# Symbols analysed.
SYMBOLS = ("NIFTY", "BANKNIFTY")

# Minimum OTM strikes for an SVI fit on one expiry: two observations per free parameter
# (raw SVI has five). Fewer points leave too few residual degrees of freedom to tell a fit
# from an interpolation. Chosen from that rule, not tuned on results.
MIN_STRIKES_FOR_SVI = 10

# Smile model used for the published surface (see surface.MODELS). Chosen by the evaluation rule
# in `indexvol compare` on the selection half of the sessions.
SURFACE_MODEL = "svi_vega"

# An expiry is flagged thin when the median traded volume (lots) of its fitted OTM strikes is
# below this. A flag only: thin expiries are still fitted and counted; the report also shows
# errors on the other expiries. Chosen as a round number, not tuned on results.
THIN_MEDIAN_VOLUME = 10

# Days per year for converting calendar days to year fractions (ACT/365).
DAYS_PER_YEAR = 365.0

# Sessions used for the committed report: an explicit, inclusive trade-date window so that the
# report is reproducible whatever else sits in data/raw/. Set when the data was fetched.
REPORT_START = "2026-09-07"
REPORT_END = "2026-12-04"
