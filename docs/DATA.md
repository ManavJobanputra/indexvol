# Data

## Source

End-of-day NSE F&O bhavcopy, UDiFF format, one ZIP per trading session:

```
https://nsearchives.nseindia.com/content/fo/BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv.zip
```

and India VIX from the same host:

```
https://nsearchives.nseindia.com/content/indices/ind_close_all_DDMMYYYY.csv
```

Requests set a desktop browser `User-Agent` and `Referer: https://www.nseindia.com/`, are made
sequentially at most once per second, retry with exponential backoff, and are cached unchanged at
`data/raw/<original file name>`. A cache hit never touches the network. Holidays and missing files
are recorded in the fetch result, never filled in.

Files are fetched by `indexvol fetch` (`src/indexvol/data.py`). No live option-chain endpoint is
used.

## Columns used

| Column | Meaning |
|---|---|
| `TradDt` | Trade date of the session |
| `FinInstrmTp` | Instrument type: `IDO` index options, `IDF` index futures |
| `TckrSymb` | Underlying symbol (`NIFTY`, `BANKNIFTY`, ...) |
| `XpryDt` | Expiry date |
| `StrkPric` | Strike price |
| `OptnTp` | `CE` / `PE` (mapped to `C` / `P`) |
| `ClsPric` | Last traded close price (the price used throughout) |
| `SttlmPric` | Daily settlement price |
| `UndrlygPric` | Underlying index close |
| `OpnIntrst` | Open interest |
| `TtlTradgVol` | Total traded volume |
| `NewBrdLotQty` | Lot size |

Index options are confirmed as `FinInstrmTp == "IDO"` and index futures as `"IDF"` by inspecting a
downloaded file, not assumed.

## Close vs settlement

NSE documentation describes `ClsPric` as the last traded price of the day (or the close of the
session for that contract) and `SttlmPric` as the exchange's daily settlement price. The settlement
price for index options is derived by the exchange from the settlement price of the underlying
futures using a proprietary method.

**What was verified from the file:** for liquid strikes `ClsPric` and `SttlmPric` often differ, and
`SttlmPric` is frequently the smoother series. Illiquid strikes have `TtlTradgVol == 0` but still
carry a `ClsPric` (often a stale carry-over) and a `SttlmPric`.

**What could not be verified:** the exact settlement algorithm, and whether `ClsPric` on a
zero-volume strike is a genuine close or a stale previous print. We therefore filter zero-volume
rows and use `ClsPric` as the observed price. Every reported surface error is against this close;
the data carries **no bid/ask**, so there is no mid price and no half-spread.

## Sample

The committed results cover the 20 most recent sessions retrieved at build time (2025-10-29 through
2025-11-28), except 2025-11-05 which is a market holiday (no file on the server). The exact set is
whatever `data/raw/` contains; `indexvol report` enumerates it.
