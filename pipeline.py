"""
pipeline.py
-----------
End-to-end Phase 1 pipeline:
    CSV -> normalise -> graph -> communities -> centrality -> cycles
        -> typologies -> risk.

IMPORTANT (req. #1): analysis ALWAYS runs on the COMPLETE graph. Node capping
is a visualisation concern only (see visualization.viz_subgraph / app.py) and
never restricts what is analysed or scored.

Usage:
    python pipeline.py sample_trans.csv
    python pipeline.py HI-Small_sample.csv --eval
"""
from __future__ import annotations

import argparse
import logging

from config import CONFIG
from data_loader import load_transactions
from graph_builder import build_graph
from graph_analytics import (compute_centrality, detect_communities,
                             detect_cycles, suspicious_cycles, cycle_node_set)
from risk_scoring import score_accounts, top_risky_communities
from typologies import tag_typologies, typology_summary

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def run(path: str, cycle_len: int | None = None) -> dict:
    """Analyse the FULL transaction graph. No capping here by design."""
    cycle_len = cycle_len or CONFIG.cycle_max_len

    logger.info("Loading %s", path)
    edges = load_transactions(path)
    G = build_graph(edges)
    logger.info("Full graph: %d accounts, %d account-pairs",
                G.number_of_nodes(), G.number_of_edges())

    communities = detect_communities(G)
    centrality = compute_centrality(G)
    all_cycles = detect_cycles(G, max_len=cycle_len)
    cycles = suspicious_cycles(G, all_cycles)  # round-tripping only
    scored = score_accounts(G, centrality, communities, cycles)
    typologies = tag_typologies(G, centrality, cycle_node_set(cycles))
    # Attach a compact typology string to each scored row for display.
    scored["typologies"] = scored.index.map(
        lambda n: ", ".join(typologies.get(n, [])))

    return {
        "edges": edges,
        "graph": G,
        "communities": communities,
        "cycles": cycles,
        "scored": scored,
        "typologies": typologies,
    }


def _print_report(res: dict, do_eval: bool = False) -> None:
    G, scored, cycles = res["graph"], res["scored"], res["cycles"]
    print("=" * 64)
    print(f"Graph:        {G.number_of_nodes():,} accounts, "
          f"{G.number_of_edges():,} account-pairs")
    print(f"Communities:  {scored['community'].nunique()}")
    print(f"Cycles:       {len(cycles)} suspicious round-trips "
          f"({len(cycle_node_set(cycles))} accounts)")
    print("-" * 64)
    print("TYPOLOGY COUNTS")
    print(typology_summary(res["typologies"]).to_string() or "  (none)")
    print("-" * 64)
    print("TOP 10 RISKIEST ACCOUNTS")
    cols = ["risk_score", "community", "in_degree", "out_degree", "typologies"]
    print(scored[cols].head(10).to_string())
    print("-" * 64)
    print("TOP RISKY COMMUNITIES (candidate fraud rings)")
    print(top_risky_communities(scored).to_string())

    if do_eval:
        from evaluation import evaluate, summarise
        print("-" * 64)
        print("EVALUATION vs Is Laundering")
        print(summarise(evaluate(scored, res["edges"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--cycle-len", type=int, default=None)
    ap.add_argument("--eval", action="store_true",
                    help="also print evaluation against Is Laundering labels")
    args = ap.parse_args()
    res = run(args.path, cycle_len=args.cycle_len)
    _print_report(res, do_eval=args.eval)