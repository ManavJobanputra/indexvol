# Limitations

- **End-of-day closes are not synchronous.** Option closes and the underlying/futures close are
  recorded at different times within the session. The forward and IV for one strike can therefore
  embed small timing mismatches, especially around the close.
- **No bid/ask.** The bhavcopy carries a single close price per contract, not a bid and an ask.
  There is no mid and no half-spread. Every repricing error is measured against this close, so part
  of the error is close-price noise, not model misfit.
- **Zero-volume strikes are excluded.** Illiquid strikes carry a `ClsPric` but no traded volume;
  their close may be a stale carry-over. Dropping them removes much of the far wing.
- **Rate assumption.** A single continuously-compounded rate (`config.py`) is applied to every
  snapshot; it is not observed from the market. A +/-100 bp change moves forwards and IVs slightly;
  the report shows the sensitivity.
- **Forward method.** The forward comes from put-call parity over the five nearest strikes; where
  those are unavailable it falls back to the futures close or a futures-curve interpolation. The
  method is flagged per expiry, and a small parity-vs-futures gap is expected.
- **SVI limits.** Raw SVI is a five-parameter fit per expiry. It cannot represent very short-dated
  smiles with extreme curvature perfectly, and the calendar interpolation is linear in total
  variance, so it will not capture rich term-structure shapes between expiries. Fits are
  unconstrained across expiries, so calendar arbitrage can appear and is reported, not hidden.
- **Sample size.** Results cover the 20 most recent cached sessions (roughly one month). This is
  enough to show the surface and its stability, not to characterise a full volatility regime.
- **Python version.** The build environment uses Python 3.14; the record in `metrics.json` is the
  interpreter actually used.
