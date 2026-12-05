"""Configuration constants.

The discount rate is a single assumed value used for every snapshot. NSE end-of-day
bhavcopy data does not ship a risk-free curve, so this is an explicit modelling
assumption, not an observed input.
"""

# Annualised continuously-compounded risk-free rate used for discounting and for the
# put-call parity forward. Assumption: the Reserve Bank of India monetary-policy repo
# rate, 5.50%, effective 2025-06-06, held constant across the sample. Results are
# reported at +/- 100 bp in the sensitivity section of the report.
RATE = 0.055
RATE_SOURCE = "RBI repo rate 5.50% effective 2025-06-06 (assumed constant)"
RATE_ASOF = "2025-11-28"

# Symbols analysed.
SYMBOLS = ("NIFTY", "BANKNIFTY")

# Minimum usable strikes for a raw-SVI fit on a single expiry.
MIN_STRIKES_FOR_SVI = 6

# Days per year for converting calendar days to year fractions.
DAYS_PER_YEAR = 365.0
