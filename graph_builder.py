"""
graph_builder.py
----------------
Builds a weighted directed graph from the tidy edge DataFrame.

Parallel transactions between the same account pair are AGGREGATED into a single
edge carrying:
    weight      -> total USD flowed
    count       -> number of transactions
    launder     -> 1 if any aggregated txn was labelled laundering
    currencies  -> number of distinct currencies used on the pair

Aggregation keeps this tractable: HI-Small has ~5M transactions but far fewer
unique account pairs, so the graph is much smaller than the raw row count.
"""
from __future__ import annotations

import networkx as nx
import pandas as pd


def build_graph(edges: pd.DataFrame, sort: bool = False) -> nx.DiGraph:
    """edges (from data_loader.load_transactions) -> weighted nx.DiGraph.

    Uses a vectorised groupby + nx.from_pandas_edgelist instead of a per-row
    Python loop, so building the graph stays fast at HI-Small scale.
    """
    agg = (
        edges.groupby(["from_node", "to_node"], sort=sort)
        .agg(
            weight=("amount_usd", "sum"),
            count=("amount_usd", "size"),
            launder=("is_laundering", "max"),
            currencies=("currency", "nunique"),
        )
        .reset_index()
    )
    agg["weight"] = agg["weight"].astype(float)
    agg["count"] = agg["count"].astype(int)
    agg["launder"] = agg["launder"].astype(int)
    agg["currencies"] = agg["currencies"].astype(int)

    return nx.from_pandas_edgelist(
        agg, source="from_node", target="to_node",
        edge_attr=["weight", "count", "launder", "currencies"],
        create_using=nx.DiGraph,
    )


if __name__ == "__main__":
    from data_loader import load_transactions
    G = build_graph(load_transactions("sample_trans.csv"))
    print(f"Graph: {G.number_of_nodes():,} nodes, {G.number_of_edges():,} edges")