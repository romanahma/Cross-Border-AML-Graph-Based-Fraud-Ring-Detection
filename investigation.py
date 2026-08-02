"""
investigation.py
----------------
Helpers that power the investigator UI:

  * neighbor_table(): professional counterparty table for one account (req. #3)
    - amount sent / received, txn count, currencies, neighbour risk, community,
      laundering label -- sortable/filterable in the dashboard.
  * viz_subgraph(): choose which nodes to RENDER. Capping happens HERE, on the
    display only, never on the analysis (req. #1).
"""
from __future__ import annotations

from typing import List, Set

import pandas as pd


def neighbor_table(account: str, edges: pd.DataFrame,
                   scored: pd.DataFrame) -> pd.DataFrame:
    """Aggregated counterparty view for one account."""
    out = (edges[edges["from_node"] == account]
           .groupby("to_node")
           .agg(amount_sent=("amount_usd", "sum"),
                sent_txns=("amount_usd", "size"),
                sent_currencies=("currency", "nunique"),
                sent_laundering=("is_laundering", "max"))
           .rename_axis("counterparty"))
    inc = (edges[edges["to_node"] == account]
           .groupby("from_node")
           .agg(amount_received=("amount_usd", "sum"),
                recv_txns=("amount_usd", "size"),
                recv_currencies=("currency", "nunique"),
                recv_laundering=("is_laundering", "max"))
           .rename_axis("counterparty"))

    tbl = out.join(inc, how="outer").fillna(0)
    if tbl.empty:
        return tbl

    tbl["amount_sent"] = tbl["amount_sent"].round(2)
    tbl["amount_received"] = tbl["amount_received"].round(2)
    tbl["txn_count"] = (tbl["sent_txns"] + tbl["recv_txns"]).astype(int)
    tbl["currencies"] = tbl[["sent_currencies", "recv_currencies"]].max(axis=1).astype(int)
    tbl["laundering_edge"] = tbl[["sent_laundering", "recv_laundering"]].max(axis=1).astype(int)

    # Join neighbour risk + community.
    tbl = tbl.join(scored[["risk_score", "community"]]
                   .rename(columns={"risk_score": "neighbour_risk"}))
    tbl["neighbour_risk"] = tbl["neighbour_risk"].fillna(0).round(1)
    tbl["community"] = tbl["community"].fillna(-1).astype(int)

    cols = ["neighbour_risk", "amount_sent", "amount_received", "txn_count",
            "currencies", "community", "laundering_edge"]
    return tbl[cols].sort_values("neighbour_risk", ascending=False)


def viz_subgraph(scored: pd.DataFrame, edge_list: List[tuple],
                 focus_nodes: List[str], max_nodes: int = 400,
                 min_risk: float = 0.0, min_edge_weight: float = 0.0,
                 community: int | None = None,
                 suspicious_only: bool = False,
                 laundering_only: bool = False,
                 cycle_nodes: Set[str] | None = None) -> Set[str]:
    """Return the set of nodes to RENDER (display cap + filters). Analysis is
    unaffected; this only decides what the network view shows."""
    cycle_nodes = cycle_nodes or set()
    keep: Set[str] = set(focus_nodes)

    # Expand one hop around the focus, respecting edge-weight / laundering filters.
    for u, v, w, c, launder in edge_list:
        if min_edge_weight and w < min_edge_weight:
            continue
        if laundering_only and not launder:
            continue
        if u in focus_nodes or v in focus_nodes:
            keep.add(u); keep.add(v)

    # Apply node-level filters.
    def node_ok(n: str) -> bool:
        if n not in scored.index:
            return False
        if min_risk and scored.loc[n, "risk_score"] < min_risk:
            return n in cycle_nodes  # always keep cycle members
        if community is not None and int(scored.loc[n, "community"]) != community:
            return False
        if suspicious_only and scored.loc[n, "risk_score"] < 35 and n not in cycle_nodes:
            return False
        return True

    keep = {n for n in keep if node_ok(n)}

    # Hard display cap: keep the riskiest nodes if still too many.
    if len(keep) > max_nodes:
        ranked = scored.loc[list(keep)].sort_values("risk_score", ascending=False)
        keep = set(ranked.head(max_nodes).index) | (set(focus_nodes) & keep)
    return keep


if __name__ == "__main__":
    from pipeline import run
    r = run("sample_trans.csv")
    top = r["scored"].index[4]  # a non-ring account with neighbours
    print(f"Neighbours of {top}:")
    print(neighbor_table(top, r["edges"], r["scored"]).head(10).to_string())