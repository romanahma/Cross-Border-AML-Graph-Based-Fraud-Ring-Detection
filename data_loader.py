"""
data_loader.py
--------------
Loads a transaction file in IBM-AML schema and returns a clean, analysis-ready
edge DataFrame. Works on the synthetic sample AND the real Kaggle files
(HI-Small_Trans.csv, LI-Small_Trans.csv, ...).

Key jobs:
  * Build a GLOBALLY UNIQUE node id per account. In the IBM data an account
    number belongs to a bank, so the safe unique id is "<Bank>_<Account>".
  * Normalise every transaction to a common currency (USD) so cross-border,
    multi-currency amounts are comparable.

NOTE ON RATES: the table below is illustrative and static. For a portfolio
demo it's fine (it makes amounts comparable). If you want to be rigorous,
swap in historical daily rates keyed by transaction date.
"""

import pandas as pd

# Illustrative units-of-currency -> USD. Replace with real/historical rates
# if you want to defend the numbers precisely.
USD_RATES = {
    "US Dollar": 1.0,
    "Euro": 1.08,
    "UK Pound": 1.27,
    "Yen": 0.0067,
    "Rupee": 0.012,
    "Yuan": 0.14,
    "Australian Dollar": 0.66,
    "Canadian Dollar": 0.74,
    "Swiss Franc": 1.12,
    "Brazil Real": 0.20,
    "Mexican Peso": 0.058,
    "Ruble": 0.011,
    "Saudi Riyal": 0.27,
    "Shekel": 0.27,
    "Bitcoin": 60000.0,
}

# Default IBM column names -> internal names.
IBM_COLUMNS = {
    "Timestamp": "timestamp",
    "From Bank": "from_bank",
    "Account": "from_account",
    "To Bank": "to_bank",
    "Account.1": "to_account",
    "Amount Paid": "amount",
    "Payment Currency": "currency",
    "Payment Format": "format",
    "Is Laundering": "is_laundering",
}


def load_transactions(path, column_map=None, default_rate=1.0):
    """Return a tidy edge DataFrame with columns:
    from_node, to_node, amount_usd, currency, format, timestamp, is_laundering
    """
    column_map = column_map or IBM_COLUMNS
    df = pd.read_csv(path)

    missing = [c for c in column_map if c not in df.columns]
    if missing:
        raise ValueError(
            f"These expected columns are missing: {missing}. "
            f"Found columns: {list(df.columns)}. "
            f"Pass a custom column_map if your file differs."
        )

    df = df.rename(columns=column_map)[list(column_map.values())].copy()

    # Unique node ids = bank + account.
    df["from_node"] = df["from_bank"].astype(str) + "_" + df["from_account"].astype(str)
    df["to_node"] = df["to_bank"].astype(str) + "_" + df["to_account"].astype(str)

    # Currency normalisation.
    df["rate"] = df["currency"].map(USD_RATES).fillna(default_rate)
    df["amount_usd"] = df["amount"].astype(float) * df["rate"]

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    if "is_laundering" not in df.columns:
        df["is_laundering"] = 0

    edges = df[["from_node", "to_node", "amount_usd", "currency",
                "format", "timestamp", "is_laundering"]].copy()

    # Drop self-loops (an account paying itself is not an edge we care about).
    edges = edges[edges["from_node"] != edges["to_node"]].reset_index(drop=True)
    return edges


if __name__ == "__main__":
    e = load_transactions("sample_trans.csv")
    print(f"{len(e):,} edges, {pd.unique(e[['from_node','to_node']].values.ravel()).size:,} nodes")
    print(f"Total normalised flow: ${e['amount_usd'].sum():,.0f}")
    print(e.head(3).to_string())
