"""
risk_scoring.py
---------------
Combines the graph signals into an explainable per-account risk score (0-100).

This is deliberately RULE-BASED and transparent for Phase 1: every point is
traceable to a reason. In Phase 2 the GNN's fraud probability becomes one more
input here, so the score stays explainable even after the model is added.

Signals used:
  * in a detected cycle              (strong laundering indicator)
  * high betweenness / pass-through  (money-mule / intermediary behaviour)
  * high PageRank                    (controlling / hub account)
  * multi-currency activity          (cross-border layering)
  * high transaction velocity        (many small transfers)
  * fan-in / fan-out imbalance       (collector or distributor account)
"""

import numpy as np
import pandas as pd

from config import CONFIG


def _pct_rank(s):
    """0..1 percentile rank, NaN-safe."""
    r = s.rank(pct=True)
    return r.fillna(0.0)


def score_accounts(G, centrality_df, community_map, cycles, legacy_small_community=False):
    df = centrality_df.copy()
    cyc_nodes = set()
    for c in cycles:
        cyc_nodes.update(c)

    # Community sizes (very small tight communities can be rings).
    comm_series = pd.Series(community_map)
    comm_size = comm_series.map(comm_series.value_counts())

    # Currency spread per node (max currencies across its edges).
    cur_spread = {n: 0 for n in G.nodes()}
    for u, v, d in G.edges(data=True):
        cur_spread[u] = max(cur_spread[u], d.get("currencies", 1))
        cur_spread[v] = max(cur_spread[v], d.get("currencies", 1))
    cur = pd.Series(cur_spread).reindex(df.index).fillna(1)

    # Fan imbalance: |in - out| degree relative to total activity.
    total_deg = (df["in_degree"] + df["out_degree"]).replace(0, np.nan)
    fan_imbalance = ((df["in_degree"] - df["out_degree"]).abs() / total_deg).fillna(0)

    # Velocity proxy: total number of transactions touching the node.
    velocity = df["in_degree"] + df["out_degree"]

    # ---- weighted, percentile-normalised components (each 0..1) ----------
    comp = pd.DataFrame(index=df.index)
    comp["in_cycle"] = df.index.to_series().isin(cyc_nodes).astype(float)
    comp["betweenness"] = _pct_rank(df["betweenness"])
    comp["pagerank"] = _pct_rank(df["pagerank"])
    comp["multi_currency"] = ((cur - 1) / cur.max()).clip(lower=0) if cur.max() > 1 else 0.0
    comp["velocity"] = _pct_rank(velocity)
    comp["fan_imbalance"] = fan_imbalance
    if legacy_small_community:  # pre-audit dead constant, ablation only
        comp["small_community"] = 0.4
    else:
        comp["small_community"] = 1 - _pct_rank(
            comm_size.reindex(df.index).fillna(comm_size.max()))

    # Weights live in config.py (single source of truth). They catch round-trip
    # rings cleanly and elevate hub/distributor controllers, but subtle fan-out
    # mules are hard for hand-tuned rules alone -- that is the Phase 2 GNN's job.
    weights = CONFIG.weights.as_dict()

    score = sum(comp[k] * w for k, w in weights.items())
    df["risk_score"] = (score * 100).round(1)
    df["community"] = comm_series.reindex(df.index)

    # Keep the component breakdown for explainability in the dashboard.
    for k in weights:
        df[f"why_{k}"] = (comp[k] * weights[k] * 100).round(1)

    return df.sort_values("risk_score", ascending=False)


def top_risky_communities(scored_df, top_n=5):
    """Aggregate account risk to community level to surface fraud rings."""
    g = (scored_df.groupby("community")
         .agg(accounts=("risk_score", "size"),
              mean_risk=("risk_score", "mean"),
              max_risk=("risk_score", "max"))
         .sort_values("mean_risk", ascending=False))
    return g.head(top_n)