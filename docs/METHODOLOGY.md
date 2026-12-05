# Methodology

Every step below is implemented in `src/indexvol/` and run by `indexvol report`; file names are
given so each statement can be checked against the code.

## 1. Cleaning (`clean.py`)

Per trade date and symbol, index option rows (`IDO`) are dropped, with a count per reason, when:
volume is zero (their close is the previous day's, see `DATA.md`); the close is not positive; the
expiry is missing or not after the trade date; the option type is not CE/PE; no forward could be
found for the expiry; or the close breaks a no-arbitrage bound, i.e. is below the discounted
intrinsic value `e^{-rT} max(F-K, 0)` (calls) / `e^{-rT} max(K-F, 0)` (puts) or above the
discounted forward / strike. Bound breaks are reported split into in-the-money, out-of-the-money
and upper-bound; in the sample every one is an in-the-money close below intrinsic.

Time to expiry is `T = (expiry date - trade date) in calendar days / 365`.

## 2. Rate (`config.py`)

`r` is the RBI policy repo rate in force on the trade date (`RATE_SCHEDULE`, sources in
`DATA.md`), used as a continuously-compounded rate. It is passed explicitly through every step.

## 3. Forward (`forward.py`, `clean.py`)

For each expiry, every strike at which both a call and a put traded gives one estimate
`K + e^{rT}(C - P)` (put-call parity solved for F). We take the ten such strikes nearest a centre
(the same-expiry futures close if there is one, else the index close) and compute their
volume-weighted median, each pair weighted by the volume of its thinner leg, since parity needs
both legs. The search is then re-centred on that estimate and repeated once, so a long-dated
forward far from spot is not estimated from strikes near spot. With fewer than three pairs the
estimate is not used: we fall back to the futures close of the same expiry, else interpolate
`ln F` linearly in T across the futures curve (flat before the first future), else the expiry is
dropped. The method is recorded per expiry. Where a future of the same
expiry exists, the gap `F_futures / F_parity - 1` is reported in basis points
(`forwards[].futures_gap_bp` in `metrics.json`; median, p90 and maximum of its absolute value in
`summary`).

## 4. Pricing and Greeks (`pricing.py`, `greeks.py`)

Black-76 on the forward:

```
C = e^{-rT} [ F N(d1) - K N(d2) ]      P = e^{-rT} [ K N(-d2) - F N(-d1) ]
d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt T),   d2 = d1 - sigma sqrt T
```

Analytic Greeks with respect to the forward: delta `e^{-rT} N(d1)` (call) or `-e^{-rT} N(-d1)`
(put); gamma `e^{-rT} n(d1) / (F sigma sqrt T)`; vega `F e^{-rT} n(d1) sqrt T` per 1.00 of vol;
theta per year with F held fixed, `e^{-rT} [ r V_u - F n(d1) sigma / (2 sqrt T) ]` where `V_u` is
the undiscounted value. Reports show vega per vol point (`vega / 100`) and theta per calendar day
(`theta / 365`): the per-contract table `results/greeks_<symbol>_<date>.csv` and the heatmaps,
which are computed at the forward interpolated (in `ln F`, linear in T) between fitted expiries.

## 5. Implied volatility (`iv.py`)

For each contract, find sigma with Black-76 equal to the close. The solver runs on whole arrays:
Newton steps `sigma <- sigma - (model - price) / vega`, kept inside a bracket `[1e-6, 5]` that
shrinks every iteration; a step that would leave the bracket is replaced by bisection. Prices are
first checked against the bounds above (reason codes `below_intrinsic`, `above_bound`,
`expired`, `no_convergence`). In-the-money contracts are inverted through their time value,
which by put-call parity is the price of the out-of-the-money option at the same strike. Tests
compare the result with scipy's Brent root finder and with independently computed golden prices.

## 6. Smiles (`svi.py`, `ssvi.py`, `surface.py`)

Only out-of-the-money options are fitted: puts with `K <= F`, calls with `K >= F` (where `K == F`
exactly, the call is kept). Coordinates: log-moneyness `k = ln(K/F)` and total implied variance
`w = sigma^2 T`. An expiry needs at least ten such strikes (two per SVI parameter).

**Raw SVI** per expiry:

```
w(k) = a + b ( rho (k - m) + sqrt((k - m)^2 + s^2) )
```

**Constrained fit.** Two conditions hold exactly through the parameterisation: minimum variance
`a + b s sqrt(1 - rho^2) >= 0`, and Roger Lee's wing bound `b (1 + |rho|) <= 2`. `|rho| < 1` and
`s > 0` are box bounds. Two more are hinge penalties: Gatheral's butterfly condition

```
g(k) = (1 - k w' / (2 w))^2 - (w'^2 / 4)(1/w + 1/4) + w'' / 2  >=  0
```

on the observed k range, and, against every earlier fitted expiry (expiries are fitted in order of
maturity), no calendar arbitrage `w(k) >= w_earlier(k)` on the k range both observe. Every earlier
expiry, not only the previous one: two expiries can cross at a k that the expiries between them
do not observe (seen on NIFTY 2026-11-02, a 1-day and a 21-day expiry at k = 0.089). The calendar
penalty uses the same 101-point grids as the check below. Residuals can be
vega-weighted relative total variance, unweighted relative total variance, or implied vol. Six
starting points (one fixed, five from a fixed-seed generator); the best is kept. A fit that ends
on a parameter bound is flagged and counted (`fits.on_bound_counts`). The unconstrained original is
kept as `raw_svi` for comparison.

**SSVI** (Gatheral and Jacquier), one joint surface:

```
w(k, theta) = theta/2 (1 + rho phi k + sqrt((phi k + rho)^2 + 1 - rho^2)),
phi(theta) = eta / (theta^gamma (1 + theta)^(1 - gamma))
```

with `eta (1 + |rho|) <= 2`, `0 < gamma <= 1/2`, and the ATM total variance `theta` strictly
increasing across expiries, all enforced by the parameterisation. The same g(k) and calendar
checks are run on it.

**Surface.** Total variance is interpolated linearly in T at fixed k between fitted expiries. The
surface returns NaN before the first and after the last fitted expiry, and outside the k range
observed on both bracketing expiries (on an expiry itself, outside its own observed range). There
is no extrapolation.

**Baseline.** PCHIP, a shape-preserving piecewise cubic interpolant, through the observed total
variances of each expiry, also without extrapolation.

## 6a. Choosing the smile model (`compare.py`, `indexvol compare`)

Candidates: unconstrained raw SVI; constrained SVI with vega-weighted, unweighted, or implied-vol
residuals; power-law SSVI with the same three residual choices. PCHIP is scored alongside. The
sessions are split by date: the first half selects, the second half only reports. The rule:
among models with zero butterfly and zero calendar violations on the selection half, take the
lowest pooled median absolute implied-vol error on held-out strikes; ties within 0.005 vol points
go to fewer parameters, then fewer fits on a bound. PCHIP is never chosen.

The result, with every number, is in `results/MODEL_COMPARISON.md`. Constrained, vega-weighted
SVI is chosen. Unconstrained SVI is slightly more accurate but has hundreds of butterfly
violations. PCHIP has about half the held-out error of every SVI variant. The power-law SSVI, one
`rho` and one `phi(theta)` shared by expiries from a few days to two years, underfits badly; a
per-expiry `rho` (eSSVI) was not among the candidates.

The rule is not pre-registered: it was written after results of an earlier version on a 2025
sample had been seen, and the model in use then was one of the candidates. What it does fix is the
split: the model is chosen on the first half of the 2026 sessions and the second half is only
reported. After an independent review, two defects were fixed (the forward estimator above,
and the penalty scale for implied-vol residuals) and the comparison re-run; the choice did not
change.

Parameters are not identified. Many fits end on a box bound, mostly `m` (the smile's vertex sits
outside the observed strikes of a monotone short-dated smile), and moving that bound moves `m` a
lot for almost no change in fit. The fitted curve is meaningful; individual SVI parameters, and
their day-to-day changes, are not.

## 7. Errors

All errors are against the close price; the data has no bid/ask.

- **Solver round trip**: invert, reprice, compare. Validates the inverter only.
- **Fit error**: each observed OTM strike priced from its expiry's fitted smile, against its close.
- **Held-out error**: every fourth strike of each expiry is removed, the smiles are refitted on the
  rest, and the removed strikes are priced. Every model is scored on exactly the same points.

Each is reported as the median absolute error in % of the close, in index points, and in implied
vol points, pooled over all points of the sample. The held-out test removes every fourth traded strike, so
each held-out strike sits between strikes that stay in the fit: it measures interpolation, not
extrapolation into the wings or prediction of the next day. The forward of an expiry is estimated before the split,
so held-out strikes can be among its parity pairs. Moneyness buckets are in `|k|`, not standardised
by `sigma sqrt(T)`, so the same bucket is deeper in the money for a short expiry than a long one.

## 8. Arbitrage diagnostics (`arbitrage.py`)

- Butterfly: count of points with `g(k) < -1e-8` on a 201-point grid over each fitted expiry's
  observed k range.
- Calendar: over every pair of fitted expiries (not only neighbours), count of points where the
  longer one has lower total variance, on a 101-point grid over the k range both observe.

Thin expiries: an expiry whose fitted OTM strikes have a median traded volume below 10 lots is
flagged `thin`. It is still fitted and counted everywhere; the report adds held-out errors on the
other expiries alone, and the smile figure draws thin expiries dashed.

## 9. Rate sensitivity (`sensitivity.py`)

On the first, middle and last session, the whole pipeline (forwards, IVs, fits) is rerun at the
scheduled rate and at +/-100 bp, and the change in 30-day ATM implied vol is reported.

## 10. A VIX-style index (`vix.py`)

NSE's India VIX method (NSE white paper "India VIX", sections 3 to 6) applied to the end-of-day
file. Per expiry,

```
sigma^2 = (2/T) sum_i (dK_i / K_i^2) e^{RT} Q(K_i) - (1/T) (F/K0 - 1)^2
```

over out-of-the-money strikes, with `K0` the first strike below the forward `F` and the call/put
average at `K0`; the near and next monthly expiries (rolling with three trading days left) are
interpolated to 30 days and the square root times 100 is the index. Differences forced by the
data: `Q` is the close price of traded options, not a bid/ask mid, and there is no 30% spread
filter; untraded strikes between traded ones are filled with the same natural cubic spline (a
negative spline value is set to zero); `F` is the futures close, not the last traded price; the
rate is the repo rate, not MIBOR. A test reproduces the white paper's worked example.

## 11. Daily factors and realised vol (`factors.py`)

From each day's surface: 30-day ATM vol; 25-delta risk reversal and butterfly at 30 days, with
the 25-delta strikes found by a root search on the forward delta at each strike's own smile vol;
and the 90-day minus 30-day ATM vol. A factor is missing when the surface does not cover the
point it needs. Realised vol on day t is the sqrt(252)-annualised standard deviation of the 20
daily log changes of the index close ending at t. With 60 sessions these series are descriptive.
