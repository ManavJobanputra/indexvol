"""Data acquisition: NSE F&O bhavcopy and India VIX, with caching and polite rate limits.

Only this module touches the network. A cache hit never touches the network.
"""

from __future__ import annotations

import datetime as dt
import io
import logging
import time
import zipfile
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

NSE_ARCHIVE = "https://nsearchives.nseindia.com"
BHAVCOPY_URL = NSE_ARCHIVE + "/content/fo/BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"
VIX_URL = NSE_ARCHIVE + "/content/indices/ind_close_all_{dmy}.csv"
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)
HEADERS = {"User-Agent": USER_AGENT, "Referer": "https://www.nseindia.com/"}
MIN_INTERVAL = 1.0  # seconds between requests
MAX_RETRIES = 5

_last_request = [0.0]


def _throttle() -> None:
    elapsed = time.time() - _last_request[0]
    if elapsed < MIN_INTERVAL:
        time.sleep(MIN_INTERVAL - elapsed)
    _last_request[0] = time.time()


class FetchBlocked(RuntimeError):
    """NSE refused the request (HTTP 401/403/429). We stop instead of retrying around a block."""


def _get(url: str, session) -> requests.Response | None:
    """GET with throttling and retries. Returns None only for 404 (no file for that day)."""
    delay = 2.0
    for attempt in range(MAX_RETRIES):
        _throttle()
        try:
            resp = session.get(url, headers=HEADERS, timeout=30)
        except requests.RequestException as exc:  # network error: retry with backoff
            logger.warning("request error %s: %s", url, exc)
            resp = None
        if resp is not None:
            if resp.status_code == 200 and resp.content:
                return resp
            if resp.status_code == 404:
                return None
            if resp.status_code in (401, 403, 429):
                raise FetchBlocked(f"HTTP {resp.status_code} for {url}")
        logger.warning(
            "attempt %d failed for %s (status=%s)", attempt + 1, url,
            getattr(resp, "status_code", "err"),
        )
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"giving up on {url} after {MAX_RETRIES} attempts")


def bhavcopy_path(raw_dir: Path, date: dt.date) -> Path:
    ymd = date.strftime("%Y%m%d")
    return raw_dir / f"BhavCopy_NSE_FO_0_0_0_{ymd}_F_0000.csv.zip"


def vix_path(raw_dir: Path, date: dt.date) -> Path:
    dmy = date.strftime("%d%m%Y")
    return raw_dir / f"ind_close_all_{dmy}.csv"


def fetch_bhavcopy(date: dt.date, raw_dir: Path, session: requests.Session | None = None) -> bool:
    """Download one bhavcopy zip unchanged into ``raw_dir``. Returns True on success."""
    dest = bhavcopy_path(raw_dir, date)
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    raw_dir.mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    resp = _get(BHAVCOPY_URL.format(ymd=date.strftime("%Y%m%d")), sess)
    if resp is None:
        return False
    dest.write_bytes(resp.content)
    return True


def fetch_vix(date: dt.date, raw_dir: Path, session: requests.Session | None = None) -> bool:
    dest = vix_path(raw_dir, date)
    if dest.is_file() and dest.stat().st_size > 0:
        return True
    raw_dir.mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    resp = _get(VIX_URL.format(dmy=date.strftime("%d%m%Y")), sess)
    if resp is None:
        return False
    dest.write_bytes(resp.content)
    return True


def read_bhavcopy(path: Path) -> pd.DataFrame:
    """Read a bhavcopy zip into a DataFrame, columns as strings where possible."""
    with zipfile.ZipFile(path) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as fh:
            data = fh.read()
    return pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")


def read_vix(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, encoding="utf-8-sig")


def trading_days_before(end: dt.date, count: int) -> list[dt.date]:
    """Candidate weekdays before ``end`` (holidays filtered later by download success)."""
    days: list[dt.date] = []
    d = end
    while len(days) < count:
        if d.weekday() < 5:
            days.append(d)
        d -= dt.timedelta(days=1)
    return days


def fetch_recent(end: dt.date, count: int, raw_dir: Path, session=None) -> dict:
    """Download up to ``count`` most recent trading sessions on or before ``end``.

    Weekdays with no file on the server (HTTP 404) are recorded as ``missing`` (holidays). A refusal
    (403/429) raises :class:`FetchBlocked`. Returns ``downloaded`` (newest first), ``missing``,
    ``vix_missing`` and the ``first``/``last`` session dates.
    """
    session = session or requests.Session()
    downloaded, missing, vix_missing = [], [], []
    candidate = end
    guard = 0
    while len(downloaded) < count and guard < count * 3 + 10:
        guard += 1
        if candidate.weekday() >= 5:
            candidate -= dt.timedelta(days=1)
            continue
        if fetch_bhavcopy(candidate, raw_dir, session):
            downloaded.append(candidate.isoformat())
            if not fetch_vix(candidate, raw_dir, session):
                vix_missing.append(candidate.isoformat())
        else:
            missing.append(candidate.isoformat())
        candidate -= dt.timedelta(days=1)
    return {
        "downloaded": downloaded, "missing": missing, "vix_missing": vix_missing,
        "first": min(downloaded) if downloaded else None,
        "last": max(downloaded) if downloaded else None,
    }


def staleness_warning(newest: str | None, today: dt.date, max_age_days: int = 7) -> str | None:
    """Warning text if the newest session is more than ``max_age_days`` calendar days old."""
    if newest is None:
        return "WARNING: no sessions downloaded"
    age = (today - dt.date.fromisoformat(newest)).days
    if age > max_age_days:
        return (f"WARNING: newest session {newest} is {age} days old (> {max_age_days}); "
                "pass --date only if you want an older window")
    return None
