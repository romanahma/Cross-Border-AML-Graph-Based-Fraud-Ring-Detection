"""
typologies.py
-------------
Automatic money-laundering typology tagging per account (req. #10).

These are structural heuristics over the directed transaction graph. They are
intentionally simple and explainable; the Phase 2 GNN will learn subtler
variants. Tags are additive - an account can carry several.

Typologies covered:
  fan_out        one source -> many receivers (distributor / smurfing source)
  fan_in         many senders -> one receiver (collector / funnel account)
  pass_through   high in AND out with near-balanced flow (mule / layering hop)
  hub            top-percentile total degree (controller)
  in_cycle       member of a suspicious round-trip cycle
  bridge         high betweenness relative to degree (connects two clusters)
"""
from __future__ import annotations

from typing import Dict, List, Set

import networkx as nx
import pandas as pd

from config import CONFIG


def tag_typologies(G: nx.DiGraph, centrality: pd.DataFrame,
                   cycle_nodes: Set[str]) -> Dict[str, List[str]]:
    """Return {account: [typology, ...]} for every node in the graph."""
    cfg = CONFIG
    ind = centrality["in_degree"]
    outd = centrality["out_degree"]
    total = (ind + outd).replace(0, 1)
    btw = centrality["betweenness"]

    hub_cut = (ind + outd).quantile(cfg.hub_degree_pct)
    btw_cut = btw.quantile(0.99)

    tags: Dict[str, List[str]] = {n: [] for n in G.nodes()}
    for n in G.nodes():
        i, o, t = ind.get(n, 0), outd.get(n, 0), total.get(n, 1)
        out_ratio = o / t
        in_ratio = i / t

        if o >= cfg.fan_min_degree and out_ratio >= cfg.fan_ratio:
            tags[n].append("fan_out")
        if i >= cfg.fan_min_degree and in_ratio >= cfg.fan_ratio:
            tags[n].append("fan_in")
        if i >= 3 and o >= 3 and abs(i - o) / t <= 0.2:
            tags[n].append("pass_through")
        if (i + o) >= hub_cut and (i + o) >= cfg.fan_min_degree:
            tags[n].append("hub")
        if n in cycle_nodes:
            tags[n].append("in_cycle")
        if btw.get(n, 0) >= btw_cut and btw_cut > 0 and (i + o) < hub_cut:
            tags[n].append("bridge")
    return tags


def typology_summary(tags: Dict[str, List[str]]) -> pd.Series:
    """Count of accounts carrying each typology (for dashboard cards)."""
    counts: Dict[str, int] = {}
    for ts in tags.values():
        for t in ts:
            counts[t] = counts.get(t, 0) + 1
    return pd.Series(counts, dtype=int).sort_values(ascending=False)


if __name__ == "__main__":
    from pipeline import run
    from graph_analytics import cycle_node_set
    r = run("sample_trans.csv")
    tags = tag_typologies(r["graph"], r["scored"], cycle_node_set(r["cycles"]))
    print(typology_summary(tags).to_string())