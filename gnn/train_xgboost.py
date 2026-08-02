"""
gnn/train_xgboost.py
--------------------
Tabular XGBoost baseline. It sees exactly the SAME node feature matrix `x` and
the SAME train/val/test masks as GCN/GAT, but has NO access to graph structure.
This isolates "what does the graph add over the same features".

Deterministic: fixed seed, single-threaded, histogram tree method.
Class imbalance: scale_pos_weight = (#neg / #pos) computed from the TRAIN split.
Early stopping on the validation split (parallels the GNN training).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from xgboost import XGBClassifier

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gnn.config import GNN_CONFIG

logger = logging.getLogger("gnn")

# XGBoost hyperparameters (module-level: Phase 1 CONFIG and gnn/config.py are
# frozen/out-of-scope for this module). Deterministic settings are mandatory.
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=1,                 # single-thread => deterministic
    eval_metric="aucpr",
    early_stopping_rounds=30,
)


def train_xgboost(data) -> Tuple[XGBClassifier, np.ndarray]:
    """Fit XGBoost on the shared split. Returns (model, test_scores) where
    test_scores are P(laundering) aligned to the test-node order."""
    x = data.x.cpu().numpy()
    y = data.y.cpu().numpy()
    tr = data.train_mask.cpu().numpy()
    va = data.val_mask.cpu().numpy()
    te = data.test_mask.cpu().numpy()

    n_pos = int(y[tr].sum())
    n_neg = int((y[tr] == 0).sum())
    scale_pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0

    model = XGBClassifier(
        random_state=GNN_CONFIG.seed,
        scale_pos_weight=scale_pos_weight,
        **XGB_PARAMS,
    )
    model.fit(x[tr], y[tr], eval_set=[(x[va], y[va])], verbose=False)

    test_scores = model.predict_proba(x[te])[:, 1]
    logger.info("XGBoost trained | scale_pos_weight=%.2f | best_iteration=%s",
                scale_pos_weight, getattr(model, "best_iteration", "n/a"))
    return model, test_scores


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    from gnn.datasets import load_or_build
    m, s = train_xgboost(load_or_build("sample_trans.csv"))
    print("test scores:", s.shape, "min/max", round(float(s.min()), 4),
          round(float(s.max()), 4))