# IndexVol

Implied-volatility surfaces for NIFTY and BankNifty index options from the NSE end-of-day F&O
bhavcopy. The code backs out each expiry's forward from put-call parity, inverts option close
prices to implied vols, fits an arbitrage-checked SVI smile per expiry, joins the expiries into a
surface, and measures how well it prices strikes it was not fitted to, against a plain
interpolation baseline. It also rebuilds NSE's India VIX method from the same close prices.

![NIFTY smiles: close-price implied vols and constrained SVI fits](docs/figures/smiles_nifty.png)

## Results

Every number below is written by `indexvol report` from `results/metrics.json`.

<!-- BEGIN RESULTS -->
Sessions: 60 trading days, 2026-09-07 to 2026-12-04, both symbols. Model: constrained raw SVI per expiry, vega-weighted (Lee bound, butterfly and calendar penalties), total variance linear in T, no extrapolation; chosen on the first half of the sessions by a rule written after seeing results on an earlier 2025 sample (not pre-registered), see `results/MODEL_COMPARISON.md`.

| | NIFTY | BANKNIFTY |
|---|---|---|
| option rows per session (median) | 1882 | 958 |
| IVs solved per session, min / median / max | 674 / 1005 / 1402 | 252 / 440 / 740 |
| of which OTM and fitted, median | 690 | 301 |
| expiries fitted / seen (fewer than 10 strikes: not fitted) | 571 / 583 | 213 / 222 |
| SVI fit error vs close, median (in sample) | 3.28%, 1.01 pts, 0.152 vol pts | 3.00%, 3.72 pts, 0.172 vol pts |
| SVI held-out strikes, median | 3.30%, 1.05 pts, 0.155 vol pts (n=9810) | 3.03%, 3.86 pts, 0.176 vol pts (n=4283) |
| PCHIP held-out strikes, median | 1.66%, 0.48 pts, 0.077 vol pts (n=9810) | 1.48%, 1.45 pts, 0.085 vol pts (n=4283) |
| held-out, liquid expiries only (median OTM volume >= 10 lots): SVI / PCHIP vol pts | 0.155 / 0.076 (n=9785) | 0.173 / 0.079 (n=4032) |
| fitted expiries flagged thin (kept in all other rows) | 6 of 571 | 18 of 213 |
| butterfly violations (grid points, all sessions) | 0 (0 sessions) | 0 (0 sessions) |
| calendar violations, every pair of expiries (grid points) | 0 (0 sessions) | 0 (0 sessions) |
| fits ending on a parameter bound | 199 | 103 |
| parity forward vs futures close, abs gap median / p90 / max | 2.4 / 5.7 / 11.9 bp (n=177) | 2.8 / 8.5 / 30.3 bp (n=175) |

Errors are medians over all points pooled across sessions, measured against the exchange close price (the data has no bid/ask, so there is no mid). Held-out: every fourth strike of each expiry is removed, the smiles are refitted on the rest, and both models are scored on the same held-out strikes.

Out of sample: on the last 30 sessions (2026-10-22 to 2026-12-04), after the model was chosen on the first half, held-out error is 0.178 vol pts for the chosen SVI, 0.173 for unconstrained SVI (657 butterfly violations) and 0.088 for PCHIP (both symbols, 7824 held-out strikes).

India VIX against this repo (NIFTY, 60 sessions): VIX minus the 30-day ATM implied vol is +1.27 vol pts (median); VIX minus a replica of NSE's VIX method run on close prices is -0.06 vol pts (median absolute gap 0.09; correlation of daily changes 0.95).

Rate sensitivity of 30-day ATM implied vol to the assumed rate (+/-100 bp), median over the sampled sessions:

| symbol | sessions | base | -100 bp | +100 bp |
|---|---|---|---|---|
| NIFTY | 3 | 13.48% | -0.008 vol pts | +0.008 vol pts |
| BANKNIFTY | 3 | 14.81% | -0.008 vol pts | +0.008 vol pts |
<!-- END RESULTS -->

**Reading the table.** The SVI smiles are free of butterfly and calendar arbitrage on the check
grids, but a monotone cubic interpolation (PCHIP) of the same points prices held-out strikes about
twice as accurately (in vol points). That is a real result, not a bug: five parameters per expiry
cannot follow every local wiggle of a dense weekly NIFTY smile, and PCHIP can, at the price of
guaranteeing nothing about arbitrage. The full comparison, including unconstrained SVI and SSVI,
and the rule used to choose the model on the first half of the sessions (written after seeing an
earlier 2025 sample, so not pre-registered), is in
[`results/MODEL_COMPARISON.md`](results/MODEL_COMPARISON.md).

## What is hard about it

- **Closes, not quotes.** One close price per contract, no bid/ask, and zero-volume contracts
  carry yesterday's close. Errors are against the close price; there is no mid.
- **The forward is not in the file.** It is backed out per expiry from put-call parity on the
  strikes nearest the money and checked against the futures close.
- **Arbitrage.** A free five-parameter smile fitted to noisy closes can imply a negative density or
  a longer expiry cheaper than a shorter one. The fit makes non-negative variance and Lee's wing
  bound exact and penalises butterfly and calendar arbitrage; remaining violations are counted.
- **Short expiries.** NIFTY lists weekly options; a few-day smile is steep and its closes are small.

## What it cannot do

It cannot measure error against a mid (there is none), say anything about trading performance or
forecasting (60 sessions of one regime), or price outside the observed strikes and expiries (the
surface does not extrapolate). See [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).

## Run it

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
indexvol fetch --sessions 60   # latest sessions into data/raw/ (network, 1 request/s, cached)
indexvol report                # results/ and docs/figures/ from data/raw/ (offline, fixed seeds)
indexvol compare               # model comparison, results/MODEL_COMPARISON.md (offline)
ruff check . && pytest -q      # lint and tests (no network)
```

The report window is fixed in `src/indexvol/config.py`. Fits use fixed seeds and starting points.
Two runs on the same machine and environment, and a fresh clone on that machine, gave
byte-identical `metrics.json`; across machines, BLAS builds or library versions expect agreement to
rounding, not to the byte.

## Figures

- `surface_*`: the fitted surface on the latest session as smiles at fixed maturities (7 to 180
  days) and the ATM term structure; lines stop where the data stops.
- `smiles_*`: close-price implied vols and the fitted smiles for the nearest expiries (thin
  expiries dashed).
- `atm_term_*`: ATM term structure on four dates across the sample.
- `vix_replica`: India VIX, the close-price replica of its method, and the 30-day ATM vol.
- `factors_*`: daily 30-day ATM vol with realised vol, 25-delta risk reversal and butterfly, and
  the 30-to-90-day ATM slope.
- `greeks_*`: call delta, gamma, vega (per vol point) and theta (per day) across the surface.
- `error_moneyness_*`: held-out error by moneyness, SVI against PCHIP.

Per-contract Greeks for the latest session are in `results/greeks_*.csv`.

## Docs

[Methodology](docs/METHODOLOGY.md) · [Data](docs/DATA.md) · [Limitations](docs/LIMITATIONS.md)

AI coding assistance was used to develop this repository.

## License

MIT. See [`LICENSE`](LICENSE).
