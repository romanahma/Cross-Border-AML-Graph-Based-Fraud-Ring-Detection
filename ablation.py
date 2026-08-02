"""
ablation.py
-----------
Controlled ablation to quantify each audit fix's effect on detection metrics.

For a SINGLE input file it runs the pipeline under several configurations that
toggle one fix at a time, then prints ROC-AUC / recall / precision@k / cycle
counts side by side. The delta between "ALL FIXES" and each "minus X" row is
that fix's isolated contribution -- on YOUR data, not an estimate.

CRITICAL: run this on the SAME file the two versions were compared on
(e.g. HI-Small_lp.csv). Do NOT regenerate the slice first, or the prep change
becomes an uncontrolled variable and the comparison is meaningless.

Usage:
    python ablation.py HI-Small_lp.csv
"""
from __future__ import annotations

import argparse
import pandas as pd

from data_loader import load_transactions
from graph_builder import build_graph
from graph_analytics import (compute_centrality, detect_communities,
                             detect_cycles, suspicious_cycles)
from risk_scoring import score_accounts
from evaluation import evaluate

# Each config: (label, correct_louvain, fix_small_comm, cycle_cap, legacy_sort)
CONFIGS = [
    ("PRE-AUDIT (all old)",   False, False, 500,  True),
    ("ALL FIXES (current)",   True,  True,  2000, False),
    ("  minus Louvain fix",   False, True,  2000, False),
    ("  minus small_comm fix", True, False, 2000, False),
    ("  minus cycle-cap fix",  True, True,  500,  False),
    ("  minus builder-order",  True, True,  2000, True),
]


def run_variant(edges, correct_louvain, fix_small_comm, cycle_cap, legacy_sort):
    G = build_graph(edges, sort=legacy_sort)
    communities = detect_communities(G, correct_weights=correct_louvain)
    centrality = compute_centrality(G)
    cycles = suspicious_cycles(G, detect_cycles(G, max_cycles=cycle_cap))
    scored = score_accounts(G, centrality, communities, cycles,
                            legacy_small_community=not fix_small_comm)
    return scored, cycles


def main(path):
    import time
    print(f"Loading {path} ...", flush=True)
    edges = load_transactions(path)
    print(f"Loaded {len(edges):,} transactions. Running {len(CONFIGS)} configs "
          "(each is a full pipeline on the real graph — minutes each).\n",
          flush=True)

    rows = []
    t0 = time.time()
    for i, (label, cl, sc, cap, srt) in enumerate(CONFIGS, 1):
        print(f"[{i}/{len(CONFIGS)}] running: {label.strip()} ...", flush=True)
        ts = time.time()
        scored, cycles = run_variant(edges, cl, sc, cap, srt)
        ev = evaluate(scored, edges)
        row = {
            "config": label,
            "ROC_AUC": round(ev.roc_auc, 3),
            "PR_AUC": round(ev.pr_auc, 3),
            "P@50": f"{ev.precision_at_k.get(50, float('nan')):.0%}",
            "P@100": f"{ev.precision_at_k.get(100, float('nan')):.0%}",
            "recall@40": f"{ev.recall:.1%}",
            "FPR": f"{ev.fpr:.1%}",
            "cycles": len(cycles),
        }
        rows.append(row)
        print(f"    done in {time.time()-ts:.0f}s  ->  "
              f"ROC={row['ROC_AUC']} P@100={row['P@100']} "
              f"recall={row['recall@40']} cycles={row['cycles']}\n", flush=True)

    df = pd.DataFrame(rows).set_index("config")
    pd.set_option("display.width", 200)
    print("=" * 80)
    print(df.to_string())
    print("=" * 80)
    print(f"Total time: {time.time()-t0:.0f}s")
    print("\nRead each 'minus X' row against 'ALL FIXES': the difference is "
          "fix X's isolated contribution on this data.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    main(args.path)