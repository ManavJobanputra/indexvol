"""Shared SYNTHETIC test data. Nothing here is market data."""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from indexvol.pricing import black76_price


def make_synthetic_frame(
    F=24500.0, trade="2025-11-03", expiries=(("2025-12-03", 0.15),), r=0.055,
    strikes=None, smile=None, futures_gap_bp=None, symbol="NIFTY",
):
    """SYNTHETIC bhavcopy rows priced with Black-76 at rate ``r``.

    ``expiries`` is a sequence of (expiry date, ATM vol). ``smile(k, atm)`` returns the vol at
    log-moneyness k; default is flat. ``futures_gap_bp`` adds an IDF row per expiry priced at
    F * (1 + gap/1e4).
    """
    if strikes is None:
        strikes = np.arange(22000, 27001, 100)
    rows = []
    for expiry, atm in expiries:
        T = (pd.Timestamp(expiry) - pd.Timestamp(trade)).days / 365.0
        for K in strikes:
            k = np.log(K / F)
            vol = atm if smile is None else smile(k, atm)
            for ot, code in (("C", "CE"), ("P", "PE")):
                price = black76_price(F, K, T, r, vol, ot)
                if price < 0.05:
                    continue
                rows.append({
                    "TradDt": trade, "FinInstrmTp": "IDO", "TckrSymb": symbol,
                    "XpryDt": expiry, "StrkPric": f"{K:.2f}", "OptnTp": code,
                    "ClsPric": f"{price:.4f}", "SttlmPric": f"{price:.4f}",
                    "LastPric": f"{price:.4f}", "PrvsClsgPric": f"{price:.4f}",
                    "UndrlygPric": f"{F:.2f}", "OpnIntrst": "100", "TtlTradgVol": "500",
                    "NewBrdLotQty": "75",
                })
        if futures_gap_bp is not None:
            rows.append({
                "TradDt": trade, "FinInstrmTp": "IDF", "TckrSymb": symbol, "XpryDt": expiry,
                "StrkPric": "", "OptnTp": "", "ClsPric": f"{F * (1 + futures_gap_bp / 1e4):.4f}",
                "SttlmPric": "", "UndrlygPric": f"{F:.2f}", "OpnIntrst": "100",
                "TtlTradgVol": "500", "NewBrdLotQty": "75",
            })
    return pd.DataFrame(rows)


def write_bhavcopy_zip(df: pd.DataFrame, path):
    """Write a SYNTHETIC frame as a bhavcopy-style zip at ``path``."""
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(path.name.replace(".zip", ""), buf.getvalue())


@pytest.fixture
def synthetic_frame():
    return make_synthetic_frame
