# Limitations

What this project cannot tell you, and why. Numbers refer to the committed window (60 sessions,
2026-09-07 to 2026-12-04) and come from `results/metrics.json` and
`results/model_comparison.json`.

- **Closes, not quotes.** The bhavcopy has one close price per contract and no bid/ask, so there is
  no mid and no spread to compare against. On traded rows the close equals the settlement price
  77% of the time and the last trade only 30% of the time; how NSE forms it was not verified from
  an exchange document.
- **Most of the SVI error is model misfit, not price noise.** PCHIP, which passes through the
  neighbouring closes, prices held-out strikes with about half the SVI error, so close-price noise
  can account for at most that part. SVI's in-sample and held-out errors are almost equal: the
  rest is bias of a five-parameter smile, not overfitting.
- **Inputs are not screened, only flagged.** Any contract with volume is kept, including one-lot
  trades, and closes are not checked for monotonicity or convexity in strike before fitting.
  Expiries whose median OTM volume is under 10 lots are flagged thin (e.g. BankNifty 2027-02-23 on
  2026-12-04, median 2 lots, where implied vols within |k| < 0.05 scatter from 11.3% to 21.2%); they stay
  in every number, and the report also gives held-out errors without them.
- **Stale and missing prices.** A zero-volume contract carries the previous day's close (99.9% of
  such rows); those rows are dropped, which removes much of the far wings. In-the-money closes
  below the parity-implied intrinsic value are dropped too (all such drops are in the money).
- **Non-synchronous inputs.** Option closes, futures closes and the index close are not taken at
  the same instant. The forward is backed out of option prices (put-call parity) to limit this;
  realised vol uses the index close.
- **Forward.** Parity needs both legs to trade. With fewer than three such strikes we use the
  futures close or the futures curve; long-dated expiries with less than that are dropped
  (137 expiry-sessions, all more than 120 days out). The parity forward sits a median 2.4 bp
  (NIFTY) and 2.8 bp (BankNifty) from the same-expiry futures close, at most 30 bp.
- **Assumed rate.** The RBI repo rate on each date stands in for a risk-free curve (NSE's India
  VIX uses MIBOR). A +/-100 bp change moves the 30-day ATM vol by under 0.01 vol points.
- **Calendar-day clock.** T is calendar days / 365. A weekly option observed on Friday counts the
  weekend, so very short-dated vols are understated relative to a trading-time clock.
- **Thin expiries are not fitted.** An expiry needs at least 10 OTM strikes (two per SVI
  parameter): 12 of 583 NIFTY and 9 of 222 BankNifty expiry-sessions with a forward fall short.
- **No extrapolation.** The surface is undefined outside the observed strikes of the two
  bracketing expiries and outside the first and last fitted expiry. BankNifty lists only monthly
  options: after its November expiry (Monday 2026-11-23, expiry day included, since an expiring
  contract is dropped on its last day) the next expiry, 2026-12-29, was more than 30 days away on
  2026-11-23, -25, -26 and -27, so the 30-day ATM vol is not reported for those four sessions.
- **Arbitrage checks are numerical and partly true by construction.** Non-negative variance and
  Lee's wing bound are built into the parameterisation, so "no violations" of those is not a
  finding. Butterfly (g(k) >= 0) and calendar checks (every pair of expiries) run on grids over
  the observed k range only; the fit penalises the same conditions on grids of its own. Zero
  violations means zero on those grids, nothing more.
- **SVI parameters are not identified.** The fitted curve is meaningful; the parameters are not
  (many fits end on a box bound, mostly the vertex `m`), so do not read parameter time series.
- **The held-out test is an interpolation test.** It removes interior strikes. It does not test
  the wings, the next day, or the forward (estimated before the split, so held-out strikes may be
  among its parity pairs).
- **SSVI as tried is a restricted form** (power-law, one `rho` for all expiries); its poor score
  says nothing about richer joint surfaces such as eSSVI.
- **Sample size.** Sixty sessions is about three months of one regime: enough to show how the
  surface behaves and how stable the fits are, not to support any statement about trading,
  forecasting, or a stressed market. The model was chosen on the first 30 sessions; the clean
  out-of-sample comparison is the last 30 (in `results/MODEL_COMPARISON.md`).
