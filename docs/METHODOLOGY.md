# Methodology

## Pricing

Black-76 prices a European option on a forward `F`:

```
C = e^{-rT} [ F N(d1) - K N(d2) ]
P = e^{-rT} [ K N(-d2) - F N(-d1) ]
d1 = [ln(F/K) + 0.5 sigma^2 T] / (sigma sqrt(T)),   d2 = d1 - sigma sqrt(T)
```

Black-Scholes-Merton supplies `F = S e^{(r-q)T}` and calls Black-76. Greeks are analytic:

- `delta = dV/dF` (discounted; for a call `e^{-rT} N(d1)`, for a put `-e^{-rT} N(-d1)`).
- `gamma = d2V/dF2 = e^{-rT} n(d1) / (F sigma sqrt(T))`.
- `vega = dV/dsigma = F e^{-rT} n(d1) sqrt(T)` per 1.00 of vol. Reports show `vega/100` (per vol
  point) and label it.
- `theta = dV/dt` per year of elapsed calendar time with `F` held fixed:
  `theta = e^{-rT} [ r V_u - F n(d1) sigma / (2 sqrt(T)) ]`, where `V_u` is the undiscounted value.
  Reports show `theta/365` (per calendar day) and label it.

## Implied volatility

`implied_vol` discounts the price, checks the no-arbitrage bounds
(`max(F-K,0)` / `max(K-F,0)` discounted, up to `F`/`K` discounted), then runs a safeguarded Newton
iteration on the discounted price inside a bisection bracket `sigma in [1e-6, 5.0]`. When vega is
below `1e-14` the step falls back to bisection, so there is never a division by zero. Inverting the
discounted price (equivalently the time value) keeps the root well-conditioned. Failures return
`nan`; the vectorised API additionally returns a reason code (`ok`, `below_intrinsic`,
`above_bound`, `expired`, `no_convergence`).

## Forwards

Per `(date, symbol, expiry)` the forward is `parity_forward`: the median of
`K + e^{rT}(C - P)` over the five traded strike pairs nearest the money. `F = S e^{(r-q)T}` makes
this an estimate of the forward implied by put-call parity. When a future with the same expiry
exists, its close is compared and the gap reported in basis points. When no parity pair is
available, the forward is taken from the futures close for that expiry, or else from linear
interpolation of `ln F` across the futures curve in `T`; the method used is recorded per expiry
(`parity`, `futures`, `futures_interp`).

## Surface

Only out-of-the-money options are fitted: puts with `K <= F`, calls with `K >= F` (at `K == F`
exactly the call is kept). For each expiry with at least ten such strikes (two per SVI
parameter) we fit raw SVI on total variance `w(k) = sigma^2 T` in log-moneyness `k = ln(K/F)`:

```
w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + s^2) )
```

The fit is constrained. Minimum variance `a + b s sqrt(1 - rho^2) >= 0` and Roger Lee's wing bound
`b (1 + |rho|) <= 2` hold exactly by reparameterisation; `|rho| < 1` and `s > 0` are box bounds;
Gatheral's butterfly condition `g(k) >= 0` on the observed k range and, against the previous
expiry, `w(k) >= w_prev(k)` on the k range both observe are hinge penalties. Expiries are fitted
in order of maturity. Fits that end on a parameter bound are counted and reported. The original
unconstrained fit is kept (`constrained=False`) for comparison.

Across maturity, total variance is interpolated linearly in `T` at fixed `k`. The surface returns
NaN outside the fitted expiries and outside the k range observed on both bracketing expiries: there
is no extrapolation in `T` or in `k`. The model-free baseline is a PCHIP (monotone cubic)
interpolation of the observed `w` in `k` per expiry, also without extrapolation.

## Arbitrage diagnostics

- Butterfly: Gatheral's `g(k) >= 0` evaluated on a dense grid per fitted expiry.
- Calendar: total variance non-decreasing in `T` at fixed `k`, over each pair's shared `k` range.

Violation counts are reported. A snapshot is described as arbitrage-free only where these checks
show zero violations on the tested grid; otherwise the counts are shown as-is.

## Errors

Two separate error notions are reported:

- **Solver round trip**: invert the close to an IV, reprice, compare to the close. Near zero by
  construction; it validates the inverter and says nothing about the surface.
- **Surface repricing**: reprice each observed option using the fitted surface IV at its strike, and
  compare to the observed close. Reported as median and p90 relative error, in absolute index
  points, and in implied-vol points, plus a moneyness breakdown. Because the data has no bid/ask,
  every error is against the close, not a mid.

Holdout: every fourth strike per expiry is held out, the SVI (and PCHIP) is refit on the rest, and
the left-out strikes are scored. This measures out-of-sample interpolation quality.

## Rate assumption

A single continuously-compounded rate (see `config.py`, value and source in `results/metrics.json`)
is used everywhere. It is an assumption, not an observed input. The report includes a +/-100 bp
sensitivity.
