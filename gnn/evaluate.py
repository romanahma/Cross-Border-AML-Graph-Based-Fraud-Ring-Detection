"""
gnn/evaluate.py
---------------
Stage 3: one unified comparison of all four models on the IDENTICAL held-out
test set, scored by the frozen Phase 1 evaluate() (no duplicated metric logic):

    Rule-based (Phase 1)  |  XGBoost  |  GCN  |  GAT

The Phase 1 pipeline is run EXACTLY ONCE: its result provides both the graph/
features (for the PyG Data) and the rule-based risk_score. The heavy NetworkX
graph is freed before training to keep peak memory low (important on laptops).
"""
from __future__ import annotations

# --- OpenMP / thread safety (must be set before numpy/torch import) --------
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import gc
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
from gnn.build_pyg_data import build_data
from gnn.datasets import make_splits

logger = logging.getLogger("gnn")


def _gnn_test_scores(name: str, data, test_idx: List[int]) -> np.ndarray:
    """Train the GNN (reusing Module 4), reload its best checkpoint, and return
    P(laundering) on the test nodes."""
    res = train_model(name, data, verbose=False)
    ckpt = torch.load(res.checkpoint, weights_only=False)
    model = build_model(name, ckpt["in_channels"])
    model.load_state_dict(ckpt["state_dict"])
    device = get_device()
    model.to(device).eval()
    edge_index = (to_undirected(data.edge_index, num_nodes=data.num_nodes)
                  if getattr(model, "symmetrize_edges", False)
                  else data.edge_index)
    with torch.no_grad():
        prob = F.softmax(model(data.x.to(device), edge_index.to(device)),
                         dim=1)[:, 1].cpu().numpy()
    return prob[test_idx]


def compare(path: str) -> Tuple[pd.DataFrame, int]:
    """Run all four models on the shared test set. ONE Phase 1 pipeline run."""
    set_seed(GNN_CONFIG.seed)

    # ---- single Phase 1 run: graph/features + rule scores ---------------
    run_result = run(path)
    data, _ = build_data(run_result)
    tr, va, te = make_splits(data.y)
    data.train_mask, data.val_mask, data.test_mask = tr, va, te

    rule_full = (run_result["scored"]["risk_score"]
                 .reindex(data.node_index).to_numpy())

    # free the heavy NetworkX graph + edge table before training
    del run_result
    gc.collect()

    test_idx = torch.nonzero(data.test_mask, as_tuple=False).flatten().tolist()
    test_ids = [data.node_index[i] for i in test_idx]
    label_edges = _label_edges(data.node_index, data.y)  # identical labels for all

    # per-model (test_scores, decision_threshold)
    scores: Dict[str, Tuple[np.ndarray, float]] = {
        "Rule-based": (rule_full[test_idx], GNN_CONFIG.rule_threshold),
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
            "ROC_AUC": round(ev.roc_auc, 4), "PR_AUC": round(ev.pr_auc, 4),
            "P@10": round(pk.get(10, float("nan")), 4),
            "P@25": round(pk.get(25, float("nan")), 4),
            "P@50": round(pk.get(50, float("nan")), 4),
            "P@100": round(pk.get(100, float("nan")), 4),
            "Precision": round(ev.precision, 4), "Recall": round(ev.recall, 4),
            "F1": round(ev.f1, 4), "FPR": round(ev.fpr, 4), "FNR": round(ev.fnr, 4),
        })
    return pd.DataFrame(rows).set_index("model"), len(test_idx)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sample_trans.csv")
    ap.add_argument("--save", default=None, help="optional CSV output path")
    args = ap.parse_args()

    table, n_test = compare(args.data)
    pd.set_option("display.width", 200)
    print("\n===== UNIFIED COMPARISON (identical held-out test set) =====")
    print(table.to_string())
    print(f"\nTest nodes: {n_test} | thresholds: Rule-based="
          f"{GNN_CONFIG.rule_threshold}, prob models={GNN_CONFIG.prob_threshold}")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.save)
        print(f"saved: {args.save}")