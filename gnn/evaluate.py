"""
gnn/evaluate.py
---------------
Stage 3: one unified comparison of all four models on the IDENTICAL held-out
test set, scored by the frozen Phase 1 evaluate() (no duplicated metric logic):

    Rule-based (Phase 1)  |  XGBoost  |  GCN  |  GAT

Every model produces a per-node score on the same test nodes; each is passed
through gnn.utils.evaluate_scores (which wraps Phase 1 evaluate). Ranking
metrics (ROC-AUC/PR-AUC/P@k) are scale-invariant and thus directly comparable;
threshold metrics use each model's natural operating point (rule threshold for
the 0-100 rule score, 0.5 for probability models).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline import run                                    # frozen Phase 1
from gnn.config import GNN_CONFIG
from gnn.utils import set_seed, get_device, evaluate_scores
from gnn.models import build_model
from gnn.train import train_model, _label_edges
from gnn.train_xgboost import train_xgboost
from gnn.datasets import load_or_build

logger = logging.getLogger("gnn")


def _test_index(data) -> List[int]:
    return torch.nonzero(data.test_mask, as_tuple=False).flatten().tolist()


def _rule_scores(path: str, data, test_idx: List[int]) -> np.ndarray:
    """Phase 1 rule-based risk_score, aligned to node order, subset to test."""
    scored = run(path)["scored"]["risk_score"]
    aligned = scored.reindex(data.node_index).to_numpy()
    return aligned[test_idx]


def _gnn_test_scores(name: str, data, test_idx: List[int]) -> np.ndarray:
    """Train the GNN (reusing Module 4), reload its best checkpoint, and return
    P(laundering) on the test nodes."""
    res = train_model(name, data, verbose=False)
    ckpt = torch.load(res.checkpoint, weights_only=False)
    model = build_model(name, ckpt["in_channels"])
    model.load_state_dict(ckpt["state_dict"])
    device = get_device()
    model.to(device).eval()
    # same reverse-edge policy as training; stored Data is untouched
    edge_index = (to_undirected(data.edge_index, num_nodes=data.num_nodes)
                  if getattr(model, "symmetrize_edges", False)
                  else data.edge_index)
    with torch.no_grad():
        prob = F.softmax(model(data.x.to(device), edge_index.to(device)),
                         dim=1)[:, 1].cpu().numpy()
    return prob[test_idx]


def compare(path: str) -> pd.DataFrame:
    """Run all four models on the shared test set and return the metric table."""
    set_seed(GNN_CONFIG.seed)
    data = load_or_build(path)
    test_idx = _test_index(data)
    test_ids = [data.node_index[i] for i in test_idx]
    label_edges = _label_edges(data.node_index, data.y)  # identical labels for all

    # per-model (test_scores, decision_threshold)
    scores: Dict[str, Tuple[np.ndarray, float]] = {
        "Rule-based": (_rule_scores(path, data, test_idx), GNN_CONFIG.rule_threshold),
        "XGBoost":    (train_xgboost(data)[1], GNN_CONFIG.prob_threshold),
        "GCN":        (_gnn_test_scores("gcn", data, test_idx), GNN_CONFIG.prob_threshold),
        "GAT":        (_gnn_test_scores("gat", data, test_idx), GNN_CONFIG.prob_threshold),
    }

    rows = []
    for name, (sc, thr) in scores.items():
        ev = evaluate_scores(test_ids, sc, label_edges, threshold=thr)
        pk = ev.precision_at_k
        rows.append({
            "model": name,
            "ROC_AUC": round(ev.roc_auc, 4),
            "PR_AUC": round(ev.pr_auc, 4),
            "P@10": round(pk.get(10, float("nan")), 4),
            "P@25": round(pk.get(25, float("nan")), 4),
            "P@50": round(pk.get(50, float("nan")), 4),
            "P@100": round(pk.get(100, float("nan")), 4),
            "Precision": round(ev.precision, 4),
            "Recall": round(ev.recall, 4),
            "F1": round(ev.f1, 4),
            "FPR": round(ev.fpr, 4),
            "FNR": round(ev.fnr, 4),
        })
    return pd.DataFrame(rows).set_index("model")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sample_trans.csv")
    ap.add_argument("--save", default=None, help="optional CSV output path")
    args = ap.parse_args()

    table = compare(args.data)
    pd.set_option("display.width", 200)
    print("\n===== UNIFIED COMPARISON (identical held-out test set) =====")
    print(table.to_string())
    n_test = int(load_or_build(args.data).test_mask.sum())
    print(f"\nTest nodes: {n_test} | thresholds: Rule-based="
          f"{GNN_CONFIG.rule_threshold}, prob models={GNN_CONFIG.prob_threshold}")
    if args.save:
        table.to_csv(args.save)
        print(f"saved: {args.save}")