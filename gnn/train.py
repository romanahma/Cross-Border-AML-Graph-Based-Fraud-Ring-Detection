"""
gnn/train.py
------------
One shared, config-driven training pipeline for both GCN and GAT (no duplicated
training code). Full-batch, transductive node classification.

Features:
  * weighted cross-entropy (inverse-frequency class weights from TRAIN only)
  * early stopping on validation loss, best checkpoint saved
  * CPU/CUDA automatic
  * reverse edges added at model time for models that request it (the stored
    Data object is never modified)
  * fully deterministic (seeded via gnn.utils.set_seed)
  * validation metrics via the frozen Phase 1 evaluate() (gnn.utils.evaluate_scores)

Test set is intentionally NOT touched here; it is reserved for the final
cross-model comparison in Module 5.
"""
from __future__ import annotations

import argparse
import copy
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gnn.config import GNN_CONFIG
from gnn.utils import set_seed, get_device, evaluate_scores
from gnn.models import build_model, count_parameters
from gnn.datasets import load_or_build

logger = logging.getLogger("gnn")


@dataclass
class TrainResult:
    model_name: str
    n_params: int
    best_epoch: int
    stopped_epoch: int
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_acc: float = 0.0
    val_acc: float = 0.0
    val_metrics: dict = None
    checkpoint: str = ""


def _class_weights(y: torch.Tensor, train_mask: torch.Tensor) -> torch.Tensor:
    """Inverse-frequency weights from the TRAIN split only (no leakage)."""
    yt = y[train_mask]
    counts = torch.bincount(yt, minlength=2).float().clamp(min=1)
    n, k = float(yt.numel()), 2.0
    return n / (k * counts)


def _label_edges(node_index, y: torch.Tensor) -> pd.DataFrame:
    """Minimal edge frame that reproduces the exact account labels, so the
    frozen Phase 1 evaluate() can be reused verbatim without carrying the full
    transaction table into training. (account_ground_truth marks any node in a
    laundering edge as positive.)"""
    pos = [node_index[i] for i in torch.nonzero(y, as_tuple=False).flatten().tolist()]
    return pd.DataFrame({"from_node": pos, "to_node": pos,
                         "is_laundering": [1] * len(pos)})


def train_model(name: str, data, verbose: bool = True) -> TrainResult:
    set_seed(GNN_CONFIG.seed)
    device = get_device()

    model = build_model(name, data.x.shape[1]).to(device)
    edge_index = (to_undirected(data.edge_index, num_nodes=data.num_nodes)
                  if getattr(model, "symmetrize_edges", False)
                  else data.edge_index)

    x = data.x.to(device)
    edge_index = edge_index.to(device)
    y = data.y.to(device)
    train_mask = data.train_mask.to(device)
    val_mask = data.val_mask.to(device)

    weight = _class_weights(data.y, data.train_mask).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=GNN_CONFIG.lr,
                                 weight_decay=GNN_CONFIG.weight_decay)

    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    tr_hist, va_hist = [], []
    stopped = GNN_CONFIG.max_epochs

    for epoch in range(1, GNN_CONFIG.max_epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(x, edge_index)
        loss = criterion(out[train_mask], y[train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            out = model(x, edge_index)
            vloss = criterion(out[val_mask], y[val_mask])
        tr_hist.append(float(loss)); va_hist.append(float(vloss))

        if vloss.item() < best_val - 1e-5:
            best_val, best_state, best_epoch, wait = (
                vloss.item(), copy.deepcopy(model.state_dict()), epoch, 0)
        else:
            wait += 1
            if wait >= GNN_CONFIG.patience:
                stopped = epoch
                break
        if verbose and epoch % 25 == 0:
            logger.info("%s epoch %d | train %.4f | val %.4f",
                        name, epoch, float(loss), float(vloss))

    model.load_state_dict(best_state)

    # --- accuracies + probabilities from the best model -------------------
    model.eval()
    with torch.no_grad():
        logits = model(x, edge_index)
        pred = logits.argmax(dim=1)
        prob1 = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
    train_acc = float((pred[train_mask] == y[train_mask]).float().mean())
    val_acc = float((pred[val_mask] == y[val_mask]).float().mean())

    # --- validation metrics via frozen Phase 1 evaluate() ----------------
    val_idx = torch.nonzero(data.val_mask, as_tuple=False).flatten().tolist()
    val_ids = [data.node_index[i] for i in val_idx]
    label_edges = _label_edges(data.node_index, data.y)
    ev = evaluate_scores(val_ids, prob1[val_idx], label_edges,
                         threshold=GNN_CONFIG.prob_threshold)

    # --- save best checkpoint --------------------------------------------
    ckpt_dir = Path(GNN_CONFIG.cache_dir).parent / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt = ckpt_dir / f"{name}_best.pt"
    torch.save({"model_name": name, "state_dict": best_state,
                "in_channels": int(data.x.shape[1]),
                "feature_version": getattr(data, "feature_version", None),
                "best_epoch": best_epoch}, ckpt)

    return TrainResult(
        model_name=name, n_params=count_parameters(model),
        best_epoch=best_epoch, stopped_epoch=stopped,
        train_loss=tr_hist, val_loss=va_hist,
        train_acc=train_acc, val_acc=val_acc,
        val_metrics={
            "roc_auc": ev.roc_auc, "pr_auc": ev.pr_auc,
            "precision_at_k": ev.precision_at_k, "recall": ev.recall,
            "precision": ev.precision, "f1": ev.f1,
        },
        checkpoint=str(ckpt),
    )


def _curve(vals: List[float], n: int = 6) -> Dict[int, float]:
    """Downsample a loss curve to n points for compact reporting."""
    if not vals:
        return {}
    idxs = np.linspace(0, len(vals) - 1, min(n, len(vals))).astype(int)
    return {int(i) + 1: round(vals[int(i)], 4) for i in idxs}


def _report(res: TrainResult) -> None:
    m = res.val_metrics
    print(f"\n=== {res.model_name.upper()} ===")
    print(f"trainable params : {res.n_params:,}")
    print(f"early-stopped at  : epoch {res.stopped_epoch} "
          f"(best val @ {res.best_epoch})")
    print(f"train loss curve  : {_curve(res.train_loss)}")
    print(f"val   loss curve  : {_curve(res.val_loss)}")
    print(f"train / val acc   : {res.train_acc:.4f} / {res.val_acc:.4f}")
    print(f"val ROC-AUC       : {m['roc_auc']:.4f}")
    print(f"val PR-AUC        : {m['pr_auc']:.4f}")
    print("val Precision@k   : " +
          ", ".join(f"@{k}={v:.0%}" for k, v in m['precision_at_k'].items()))
    print(f"val Precision/Recall/F1 (thr {GNN_CONFIG.prob_threshold}): "
          f"{m['precision']:.3f} / {m['recall']:.3f} / {m['f1']:.3f}")
    print(f"checkpoint        : {res.checkpoint}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sample_trans.csv")
    ap.add_argument("--model", default="both", choices=["gcn", "gat", "both"])
    args = ap.parse_args()

    data = load_or_build(args.data)
    names = ["gcn", "gat"] if args.model == "both" else [args.model]
    for nm in names:
        _report(train_model(nm, data))