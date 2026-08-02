"""
generate_sample_data.py
------------------------
Creates a small synthetic transaction file in the SAME schema as the IBM
"Transactions for Anti-Money Laundering (AML)" Kaggle dataset, so the rest of
the pipeline can be developed and tested before you download the real data.

Real dataset columns (HI-Small_Trans.csv / LI-Small_Trans.csv):
    Timestamp, From Bank, Account, To Bank, Account.1,
    Amount Received, Receiving Currency, Amount Paid, Payment Currency,
    Payment Format, Is Laundering

We inject three classic laundering typologies with Is Laundering = 1:
    1. A cycle / round-trip (A -> B -> C -> D -> A)
    2. A fan-out mule (one source sprays many mules)
    3. A scatter-gather (many sources -> one hub -> many sinks)

Everything else is legitimate background noise.
"""

import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

RNG = random.Random(42)
np.random.seed(42)

CURRENCIES = ["US Dollar", "Euro", "UK Pound", "Yen", "Rupee", "Yuan", "Bitcoin"]
FORMATS = ["ACH", "Wire", "Cheque", "Credit Card", "Cash"]
BANKS = [f"{b:04d}" for b in range(10, 40)]
START = datetime(2022, 9, 1, 8, 0, 0)


def _acct():
    """8-hex-char account id, like the real dataset."""
    return f"{RNG.randint(0, 0xFFFFFFFF):08X}"


def _ts(minute_offset):
    return (START + timedelta(minutes=minute_offset)).strftime("%Y/%m/%d %H:%M")


def _row(frm_bank, frm_acct, to_bank, to_acct, amount, currency, fmt, minute, launder):
    # For simplicity paid == received in the same currency (no FX spread here).
    return {
        "Timestamp": _ts(minute),
        "From Bank": frm_bank,
        "Account": frm_acct,
        "To Bank": to_bank,
        "Account.1": to_acct,
        "Amount Received": round(amount, 2),
        "Receiving Currency": currency,
        "Amount Paid": round(amount, 2),
        "Payment Currency": currency,
        "Payment Format": fmt,
        "Is Laundering": launder,
    }


def generate(n_accounts=1500, n_legit_txns=2500):
    accounts = [(RNG.choice(BANKS), _acct()) for _ in range(n_accounts)]
    rows = []
    minute = 0

    # ---- legitimate background traffic ---------------------------------
    for _ in range(n_legit_txns):
        (fb, fa), (tb, ta) = RNG.sample(accounts, 2)
        rows.append(_row(fb, fa, tb, ta,
                         amount=RNG.uniform(20, 8000),
                         currency=RNG.choice(CURRENCIES),
                         fmt=RNG.choice(FORMATS),
                         minute=minute, launder=0))
        minute += RNG.randint(1, 4)

    # ---- PATTERN 1: cycle / round-trip ---------------------------------
    ring = [(RNG.choice(BANKS), _acct()) for _ in range(4)]
    amt = 9500  # kept just under a typical 10k reporting threshold
    for i in range(len(ring)):
        fb, fa = ring[i]
        tb, ta = ring[(i + 1) % len(ring)]
        rows.append(_row(fb, fa, tb, ta, amt * RNG.uniform(0.9, 0.98),
                         "US Dollar", "Wire", minute, 1))
        minute += RNG.randint(30, 120)

    # ---- PATTERN 2: fan-out mule ---------------------------------------
    src_bank, src = RNG.choice(BANKS), _acct()
    mules = [(RNG.choice(BANKS), _acct()) for _ in range(12)]
    for mb, ma in mules:
        rows.append(_row(src_bank, src, mb, ma, RNG.uniform(2000, 4000),
                         "Euro", "ACH", minute, 1))
        minute += RNG.randint(1, 10)

    # ---- PATTERN 3: scatter-gather -------------------------------------
    hub_bank, hub = RNG.choice(BANKS), _acct()
    sources = [(RNG.choice(BANKS), _acct()) for _ in range(8)]
    sinks = [(RNG.choice(BANKS), _acct()) for _ in range(8)]
    for sb, sa in sources:  # scatter in
        rows.append(_row(sb, sa, hub_bank, hub, RNG.uniform(1000, 3000),
                         "UK Pound", "Wire", minute, 1))
        minute += RNG.randint(1, 8)
    for kb, ka in sinks:  # gather out
        rows.append(_row(hub_bank, hub, kb, ka, RNG.uniform(1500, 3500),
                         "UK Pound", "Wire", minute, 1))
        minute += RNG.randint(1, 8)

    df = pd.DataFrame(rows).sort_values("Timestamp").reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate()
    out = "sample_trans.csv"
    df.to_csv(out, index=False)
    print(f"Wrote {out}: {len(df):,} transactions, "
          f"{df['Is Laundering'].sum()} labelled laundering")
    print(df.head(3).to_string())
