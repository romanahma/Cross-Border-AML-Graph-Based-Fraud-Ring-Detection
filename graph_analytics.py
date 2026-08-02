"""
graph_analytics.py
------------------
The graph-analytics layer of the AML system.

  * Community detection  -> Louvain (candidate fraud rings)
  * Centrality           -> degree / PageRank always; betweenness exactly when
                            the graph is small, sampled otherwise (exact
                            betweenness is O(V*E) and infeasible on HI-Small).
  * Cycle detection      -> bounded-length simple cycles (round-trip laundering)

All size/limit parameters come from config.py (single source of truth).
"""
from __future__ import annotations

from typing import Dict, List, Set

import community as community_louvain  # python-louvain
import networkx as nx
import numpy as np
import pandas as pd

from config import CONFIG


def detect_communities(G: nx.DiGraph, correct_weights: bool = True) -> Dict[str, int]:
    """Louvain on an undirected, weighted projection. With correct_weights=True
    reciprocal directed edges are summed exactly once. correct_weights=False
    reproduces the pre-audit (double-counted) behaviour, for ablation only.
    """
    if correct_weights:
        UG = nx.Graph()
        for u, v, d in G.edges(data=True):
            w = d.get("weight", 0.0)
            if UG.has_edge(u, v):
                UG[u][v]["weight"] += w
            else:
                UG.add_edge(u, v, weight=w)
    else:  # legacy (buggy) path
        UG = G.to_undirected()
        for u, v, d in G.edges(data=True):
            if UG.has_edge(u, v):
                UG[u][v]["weight"] = UG[u][v].get("weight", 0) + d["weight"]
    return community_louvain.best_partition(UG, weight="weight", random_state=42)


def compute_centrality(G: nx.DiGraph) -> pd.DataFrame:
    """DataFrame indexed by node with the centrality features used downstream.
    Cheap metrics always; betweenness exact below the config limit, sampled
    above it. (Closeness was removed: it was computed but never consumed.)
    """
    n = G.number_of_nodes()
    data: Dict[str, dict] = {
        "in_degree": dict(G.in_degree()),
        "out_degree": dict(G.out_degree()),
        "in_weight": {x: 0.0 for x in G.nodes()},
        "out_weight": {x: 0.0 for x in G.nodes()},
        "pagerank": nx.pagerank(G, weight="weight"),
    }
    for u, v, d in G.edges(data=True):
        data["out_weight"][u] += d["weight"]
        data["in_weight"][v] += d["weight"]

    if n <= CONFIG.exact_centrality_limit:
        data["betweenness"] = nx.betweenness_centrality(G, weight="weight")
    else:
        # Sample from a SORTED node order so the k-sample (and thus the scores)
        # are reproducible regardless of how the graph was built. Without this,
        # changing edge/node insertion order silently perturbs betweenness and
        # ripples into the risk ranking (measured ~0.015 ROC-AUC of noise).
        k = min(CONFIG.betweenness_sample_k, n)
        Gs = nx.DiGraph()
        Gs.add_nodes_from(sorted(G.nodes()))
        Gs.add_edges_from(G.edges(data=True))
        data["betweenness"] = nx.betweenness_centrality(
            Gs, k=k, weight="weight", seed=42)

    df = pd.DataFrame(data)
    df.index.name = "node"
    return df


def detect_cycles(G: nx.DiGraph, max_len: int | None = None,
                  min_len: int | None = None,
                  max_cycles: int | None = None) -> List[List[str]]:
    """Bounded-length directed simple cycles (round-trip / layering).

    Bounded because enumerating all cycles is exponential. Defaults come from
    config: min_len skips trivial reciprocal A<->B pairs; max_cycles caps the
    enumeration so a dense real graph cannot hang the pipeline.
    """
    max_len = max_len or CONFIG.cycle_max_len
    min_len = min_len or CONFIG.cycle_min_len
    max_cycles = max_cycles or CONFIG.cycle_max_count

    cycles: List[List[str]] = []
    for cyc in nx.simple_cycles(G, length_bound=max_len):
        if len(cyc) >= min_len:
            cycles.append(cyc)
        if len(cycles) >= max_cycles:
            break
    return cycles


def suspicious_cycles(G: nx.DiGraph, cycles: List[List[str]],
                      max_cv: float | None = None) -> List[List[str]]:
    """Keep only cycles where the USD amounts around the loop are roughly EQUAL
    (low coefficient of variation) -- i.e. money is conserved hop to hop, the
    signature of round-tripping. Filters out incidental loops on dense graphs.
    """
    max_cv = CONFIG.cycle_amount_cv if max_cv is None else max_cv

    keep: List[List[str]] = []
    for cyc in cycles:
        weights, ok = [], True
        for i in range(len(cyc)):
            u, v = cyc[i], cyc[(i + 1) % len(cyc)]
            if not G.has_edge(u, v):
                ok = False
                break
            weights.append(G[u][v]["weight"])
        if not ok or not weights:
            continue
        w = np.asarray(weights, dtype=float)
        cv = w.std() / w.mean() if w.mean() > 0 else 1.0
        if cv <= max_cv:
            keep.append(cyc)
    return keep


def cycle_node_set(cycles: List[List[str]]) -> Set[str]:
    nodes: Set[str] = set()
    for c in cycles:
        nodes.update(c)
    return nodes


if __name__ == "__main__":
    from data_loader import load_transactions
    from graph_builder import build_graph

    G = build_graph(load_transactions("sample_trans.csv"))
    part = detect_communities(G)
    cent = compute_centrality(G)
    cyc = suspicious_cycles(G, detect_cycles(G))
    print(f"Communities: {len(set(part.values()))}")
    print(f"Suspicious cycles: {len(cyc)}; nodes: {len(cycle_node_set(cyc))}")
    print("Top PageRank:\n", cent["pagerank"].sort_values(ascending=False).head())