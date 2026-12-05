# Limitations

What this project cannot tell you, and why. Numbers refer to the committed window (60 sessions,
2026-09-07 to 2026-12-04) and come from `results/metrics.json`.

- **Closes, not quotes.** The bhavcopy has one close price per contract and no bid/ask. There is
  no mid and no spread, so a repricing error of a few percent may be mostly the noise in a close
  price, not model misfit. On traded rows the close equals the settlement price 77% of the time
  and the last trade only 30% of the time; how NSE forms it was not verified from an exchange
  document.
- **Stale and missing prices.** A zero-volume contract carries the previous day's close (99.9% of
  such rows); those rows are dropped, which removes much of the far wings. In-the-money closes
  below the parity-implied intrinsic value are dropped too (all such drops are in the money).
- **Non-synchronous inputs.** Option closes, futures closes and the index close are not taken at
  the same instant. The forward is backed out of option prices themselves (put-call parity), which
  limits but does not remove this.
- **Assumed rate.** The RBI repo rate on each date stands in for a risk-free curve (NSE's own
  India VIX uses MIBOR). A +/-100 bp change moves the 30-day ATM vol by under 0.01 vol points
  (`rate_sensitivity` in `metrics.json`).
- **Calendar-day clock.** T is calendar days / 365. A weekly option observed on Friday counts the
  weekend, so very short-dated vols are understated relative to a trading-time clock.
- **Thin expiries are not fitted.** An expiry needs at least 10 OTM strikes (two per SVI
  parameter). That leaves out 121 of 702 NIFTY and 27 of 240 BankNifty expiry-sessions, mostly far
  expiries with a handful of trades.
- **No extrapolation.** The surface is undefined outside the observed strikes of the two
  bracketing expiries and outside the first and last fitted expiry. BankNifty has only monthly
  options, so on 4 sessions just before the November expiry there is no expiry inside 30 days and
  the 30-day ATM vol is not reported rather than extrapolated.
- **Arbitrage checks are numerical.** Butterfly (Gatheral's g(k) >= 0) and calendar (total
  variance non-decreasing in T) are checked on grids over the observed k range of each fitted
  expiry and pair of consecutive expiries. They are penalties in the fit, not hard constraints;
  zero violations means zero on those grids.
- **Sample size.** Sixty sessions is about three months of one regime. It is enough to show how
  the surface behaves and how stable the fits are; it cannot support any statement about trading
  performance, forecasting, or how the surface behaves in a stressed market.
