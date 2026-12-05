"""Fetch behaviour without the network: a fake HTTP session stands in for NSE."""

import datetime as dt

import pytest

from indexvol import data
from indexvol.data import FetchBlocked, fetch_recent, staleness_warning


class _Resp:
    def __init__(self, status, content=b""):
        self.status_code = status
        self.content = content


class _FakeSession:
    """Serves 200 for every weekday except the given holidays (404) or blocked days (403)."""

    def __init__(self, holidays=(), blocked=()):
        self.holidays, self.blocked, self.calls = set(holidays), set(blocked), []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        for d in self.blocked:
            if d.strftime("%Y%m%d") in url or d.strftime("%d%m%Y") in url:
                return _Resp(403)
        for d in self.holidays:
            if d.strftime("%Y%m%d") in url or d.strftime("%d%m%Y") in url:
                return _Resp(404)
        return _Resp(200, b"payload")


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch):
    monkeypatch.setattr(data, "MIN_INTERVAL", 0.0)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)


def test_fetch_reports_range_and_skips_weekends_and_holidays(tmp_path):
    hol = dt.date(2026, 12, 2)
    res = fetch_recent(dt.date(2026, 12, 4), 4, tmp_path, session=_FakeSession(holidays=[hol]))
    assert res["downloaded"] == ["2026-12-04", "2026-12-03", "2026-12-01", "2026-11-30"]
    assert res["missing"] == ["2026-12-02"]
    assert (res["first"], res["last"]) == ("2026-11-30", "2026-12-04")


def test_fetch_stops_on_a_block_instead_of_calling_it_a_holiday(tmp_path):
    sess = _FakeSession(blocked=[dt.date(2026, 12, 3)])
    with pytest.raises(FetchBlocked):
        fetch_recent(dt.date(2026, 12, 4), 5, tmp_path, session=sess)


def test_cache_hit_makes_no_request(tmp_path):
    sess = _FakeSession()
    fetch_recent(dt.date(2026, 12, 4), 1, tmp_path, session=sess)
    n = len(sess.calls)
    fetch_recent(dt.date(2026, 12, 4), 1, tmp_path, session=sess)
    assert len(sess.calls) == n


@pytest.mark.parametrize("newest,today,stale", [
    ("2026-12-04", dt.date(2026, 12, 5), False),
    ("2026-11-28", dt.date(2026, 12, 5), False),
    ("2026-11-27", dt.date(2026, 12, 5), True),
    ("2025-11-28", dt.date(2026, 12, 5), True),
])
def test_staleness_warning(newest, today, stale):
    assert (staleness_warning(newest, today) is not None) == stale
