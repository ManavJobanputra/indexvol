# Data

## Source

End-of-day NSE F&O bhavcopy (UDiFF format), one ZIP per trading session:

```
https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
```

and the daily index close file, which carries India VIX:

```
https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv
```

`indexvol fetch` (`src/indexvol/data.py`, the only module that touches the network) requests these
at most once per second, caches each file unchanged under `data/raw/`, and never re-downloads a
cached file. A weekday with no file (HTTP 404) is recorded as a holiday. A refusal (HTTP 401, 403
or 429) stops the run; it is never retried around. The command prints the date range it holds and
warns when the newest session is more than seven days old.

## Sample

The committed results use the window in `config.REPORT_START` / `config.REPORT_END`: 60 trading
sessions from 2026-09-07 to 2026-12-04, the latest available when the data was fetched
(2026-12-05). Weekdays without a file in that span: 2026-09-14, 2026-10-02, 2026-10-20,
2026-11-10, 2026-11-24. An earlier 22-session window (2025-10-29 to 2025-11-28) used by the first
version is still in `data/raw/` but is not part of the committed numbers.

## File format, as checked

A 2026 file (2026-12-04) was inspected before the parser was trusted: 34 columns, the same header
as the 2025 files; index options are `FinInstrmTp == "IDO"` and index futures `"IDF"`. In the
sample, NIFTY has weekly expiries (Tuesdays) plus monthly and long-dated ones; BankNifty has
monthly and longer expiries only. All 60 files parse with the same header and their `TradDt`
matches the file name.

| Column | Used as |
|---|---|
| `TradDt` | trade date |
| `FinInstrmTp` | `IDO` options, `IDF` futures |
| `TckrSymb` | `NIFTY`, `BANKNIFTY` |
| `XpryDt` | expiry date |
| `StrkPric` | strike |
| `OptnTp` | `CE` / `PE` |
| `ClsPric` | close price: of each option (used everywhere) and of each future (`IDF` rows) |
| `UndrlygPric` | index close: centres the forward search when an expiry has no future, and gives realised vol |
| `TtlTradgVol` | volume: zero-volume rows are dropped; weights the parity pairs for the forward |
| `SttlmPric`, `LastPric`, `PrvsClsgPric` | only for the checks below |

## What the close price is (measured)

NSE's exact definition of `ClsPric` and `SttlmPric` for options was not verified from an exchange
document, so we state only what the files show. Over the 60 sessions (both symbols, from
`price_fields` in `results/metrics.json`):

- Zero-volume rows: the close equals the previous day's close in 77,573 of 77,644 rows (99.9%).
  It is a stale carry-over, not a price from that day. These rows are dropped.
- Traded rows: the close equals the settlement price in 77,020 of 100,018 rows (77%) and the last
  traded price in only 29,813 (30%). So the close is not simply the last trade.

There is no bid or ask in the file. Every error in this project is measured against the close
price; there is no mid and no half-spread.

## Interest rate

No risk-free curve is in the data. We use the RBI policy repo rate in force on each trade date
(`config.RATE_SCHEDULE`), as a continuously-compounded rate. Each change was checked on
rbi.org.in:

| from trade date | repo rate | source |
|---|---|---|
| 2025-06-06 | 5.50% | Governor's Statement, 6 June 2025 |
| 2025-12-05 | 5.25% | Governor's Statement, 5 December 2025 |
| 2026-10-07 | 5.50% | Governor's Statement, 7 October 2026 |
| 2026-12-04 | 6.00% | Governor's Statement, 4 December 2026 |

The rate enters mainly through discounting: the forward is backed out of put-call parity, so most
of a rate change cancels. The report shows the 30-day ATM vol at +/-100 bp.
