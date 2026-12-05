# IndexVol

Implied volatility surface analytics for NIFTY and BankNifty index options, built from NSE
end-of-day F&O bhavcopy data. It prices options with Black-76 / Black-Scholes-Merton, inverts
observed close prices to implied volatility, fits a raw-SVI surface per expiry, interpolates
across maturity in total variance, checks for butterfly and calendar arbitrage, and reports
repricing error and Greeks. Every number in this README is produced by `indexvol report` from the
cached raw data.

![NIFTY implied volatility surface](docs/figures/smiles_nifty.png)

## What it does

- Downloads NSE F&O bhavcopy sessions and India VIX, cached under `data/raw/`.
- Cleans each session (zero volume, non-positive price, expired, bound violations, missing forward)
  with logged drop counts.
- Derives each expiry's forward from put-call parity over the five nearest strike pairs, falling
  back to the futures curve and flagging the method used.
- Inverts close prices to implied volatility with a safeguarded Newton/bisection solver.
- Fits raw SVI to out-of-the-money options per expiry (vega-weighted, bounded, fixed seed) and
  interpolates total variance linearly in maturity.
- Reports surface repricing error against the observed close, a held-out strike test, and butterfly
  and calendar arbitrage diagnostics.

## Quickstart

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'

indexvol fetch --sessions 20      # download recent sessions into data/raw/ (network)
indexvol build --date 2025-11-28  # clean and price one snapshot, prints metrics JSON
indexvol report                   # regenerate results/ and docs/figures/ from cached data (no network)
```

`indexvol report` takes no arguments, uses only `data/raw/`, and is deterministic. It is the single
command that reproduces everything committed under `results/` and `docs/figures/`.

## Results

The tables below are generated from `results/metrics.json` by `indexvol report`; do not edit them
by hand.

<!-- BEGIN RESULTS -->
Sessions: 22 trading days, 2025-10-29 to 2025-11-28, both symbols. Model: constrained raw SVI per expiry (Lee bound, butterfly and calendar penalties), total variance linear in T, no extrapolation.

| | NIFTY | BANKNIFTY |
|---|---|---|
| option rows per session (median) | 1562 | 951 |
| IVs solved per session, min / median / max | 720 / 884 / 1063 | 285 / 393 / 501 |
| of which OTM and fitted, median | 549 | 235 |
| expiries fitted / seen (fewer than 10 strikes: not fitted) | 213 / 220 | 56 / 87 |
| SVI fit error vs close, median (in sample) | 3.14%, 1.11 pts, 0.128 vol pts | 3.29%, 1.71 pts, 0.131 vol pts |
| SVI held-out strikes, median | 3.15%, 1.10 pts, 0.131 vol pts (n=2820) | 3.34%, 1.73 pts, 0.131 vol pts (n=1235) |
| PCHIP held-out strikes, median | 1.64%, 0.47 pts, 0.060 vol pts (n=2820) | 1.64%, 0.75 pts, 0.066 vol pts (n=1235) |
| butterfly violations (grid points, all sessions) | 0 (0 sessions) | 0 (0 sessions) |
| calendar violations (grid points, all sessions) | 0 (0 sessions) | 0 (0 sessions) |
| fits ending on a parameter bound | 137 | 35 |
| futures vs parity forward, median gap | -1.8 bp | 0.8 bp |

Errors are medians over all points pooled across sessions, measured against the exchange close price (the data has no bid/ask, so there is no mid). Held-out: every fourth strike of each expiry is removed, the smiles are refitted on the rest, and both models are scored on the same held-out strikes.

Rate sensitivity of 30-day ATM implied vol to the assumed rate (+/-100 bp), median over the sampled sessions:

| symbol | sessions | base | -100 bp | +100 bp |
|---|---|---|---|---|
| NIFTY | 3 | 10.83% | -0.006 vol pts | +0.006 vol pts |
| BANKNIFTY | 2 | 11.25% | -0.007 vol pts | +0.007 vol pts |
<!-- END RESULTS -->

See `results/SUMMARY.md` for the full per-session breakdown.

The two errors are kept separate. The **solver round trip** (invert the close, then reprice) is near
zero by construction and only validates the inverter. The **surface repricing error** reprices each
observed option from the fitted surface and compares to the close; that is the number in the table,
and it is against the close, never a mid, because the bhavcopy carries no bid/ask.

## Method summary

- **Pricing**: Black-76 on the forward; Black-Scholes-Merton via `F = S e^{(r-q)T}`.
- **IV**: safeguarded Newton inside a bisection bracket on the discounted price; returns a reason
  code in the vectorised API.
- **Forward**: median put-call parity forward over the five nearest strikes; futures/curve fallback,
  flagged.
- **Surface**: raw SVI `w(k) = a + b(rho(k-m) + sqrt((k-m)^2 + s^2))`, OTM only, bounded
  multi-start least squares, vega weighted, fixed seed.
- **Across maturity**: linear interpolation of total variance in `T` at fixed `k`, no extrapolation.
- **Baseline**: PCHIP interpolation of total variance in `k`.
- **Diagnostics**: Gatheral `g(k) >= 0` (butterfly), total variance non-decreasing in `T`
  (calendar).

Details in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md), data in [`docs/DATA.md`](docs/DATA.md),
caveats in [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Figures

- `docs/figures/surface_{nifty,banknifty}.png` - implied vol over (k, T), blank where undefined.
- `docs/figures/smiles_{nifty,banknifty}.png` - market smiles with SVI fits.
- `docs/figures/atm_term_{nifty,banknifty}.png` - ATM term structure.
- `docs/figures/greeks_{nifty,banknifty}_{delta,gamma,vega,theta}.png` - Greek heatmaps.
- `docs/figures/error_moneyness_{nifty,banknifty}.png` - repricing error by moneyness.
- `docs/figures/iv_vs_vix.png` - 30-day ATM IV against India VIX over the sample.

## Limitations

End-of-day closes are not synchronous; there is no bid/ask so errors are against the close; a single
assumed rate is used; forwards come from parity with a futures fallback; raw SVI is per-expiry and
the calendar interpolation is linear; the sample is 20 sessions. See
[`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Development

```
ruff check .     # lint
pytest -q        # tests (no network)
```

AI coding assistance was used to develop this repository.

## License

MIT. See [`LICENSE`](LICENSE).
