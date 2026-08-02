"""
prep_real_data.py
-----------------
The real HI-Small_Trans.csv (~5M rows, ~500MB) is too big for Streamlit's
browser uploader (200MB) and slow to graph in full. This makes a smaller,
analysis-ready slice.

Two modes:
  * time slice (default): first --rows transactions. Since the IBM file is
    time-ordered, this is a coherent early-period subgraph with the NATURAL
    laundering base rate -> best for honest evaluation.
  * --keep-all-laundering: read the whole file (chunked, low memory), keep
    EVERY labelled-laundering row + a sample of normal rows. Denser in
    positives -> good for eyeballing patterns, but base rate is inflated.

Usage:
    python prep_real_data.py HI-Small_Trans.csv --rows 300000
    python prep_real_data.py HI-Small_Trans.csv --keep-all-laundering --normal 300000
"""

import argparse
import os

import pandas as pd

LABEL_COL = "Is Laundering"


def time_slice(path, rows, out):
    df = pd.read_csv(path, nrows=rows)
    df.to_csv(out, index=False)
    return df


def keep_all_laundering(path, normal, out, chunksize=500_000):
    """Keep every laundering row + up to `normal` normal rows. Normal rows are
    filled from the stream until the target is reached, so --normal is honored
    (the previous per-chunk heuristic under-delivered)."""
    launder_parts, normal_kept = [], []
    normal_count = 0
    for chunk in pd.read_csv(path, chunksize=chunksize):
        launder_parts.append(chunk[chunk[LABEL_COL] == 1])
        if normal_count < normal:
            norm = chunk[chunk[LABEL_COL] == 0]
            need = normal - normal_count
            take = norm if len(norm) <= need else norm.sample(need, random_state=42)
            normal_kept.append(take)
            normal_count += len(take)
    df = pd.concat(launder_parts + normal_kept, ignore_index=True)
    df = df.sort_values("Timestamp").reset_index(drop=True)
    df.to_csv(out, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--rows", type=int, default=300_000,
                    help="time-slice mode: number of leading rows")
    ap.add_argument("--keep-all-laundering", action="store_true")
    ap.add_argument("--normal", type=int, default=300_000,
                    help="keep-all-laundering mode: how many normal rows to keep")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out = args.out or (
        "HI-Small_lp.csv" if args.keep_all_laundering else "HI-Small_sample.csv"
    )

    if args.keep_all_laundering:
        df = keep_all_laundering(args.path, args.normal, out)
    else:
        df = time_slice(args.path, args.rows, out)

    size_mb = os.path.getsize(out) / 1e6
    n_l = int(df[LABEL_COL].sum()) if LABEL_COL in df.columns else 0
    print(f"Wrote {out}: {len(df):,} rows, {n_l:,} labelled laundering "
          f"({n_l/max(len(df),1)*100:.3f}%), {size_mb:.1f} MB")
    if size_mb > 200:
        print("  WARNING: still >200MB. Lower --rows or use the CLI/local-path "
              "route instead of the browser uploader.")
    else:
        print("  OK to upload in the dashboard, or: python pipeline.py " + out)


if __name__ == "__main__":
    main()