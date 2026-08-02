"""
gnn/utils.py
------------
Shared Phase 2 utilities:

  * set_seed()        - full determinism (python/numpy/torch/cuda), torch optional
  * get_device()      - "cuda" if available else "cpu" (torch optional)
  * make_scored()     - wrap a per-node score vector into a Phase 1 'scored' frame
  * evaluate_scores() - the SINGLE metric path: routes every model (Rule-based,
                        XGBoost, GCN, GAT) through the frozen Phase 1 evaluate()
                        on the SAME node set, so metrics are directly comparable.

Torch is imported lazily so this module is usable/testable before torch is
installed; torch-specific determinism activates automatically once present.
"""
from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation import evaluate, EvalResult          # frozen Phase 1 (read-only)
from gnn.config import GNN_CONFIG

logger = logging.getLogger("gnn")


def set_seed(seed: Optional[int] = None) -> int:
    """Seed every RNG and request deterministic algorithms. Returns the seed."""
    seed = GNN_CONFIG.seed if seed is None else seed
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        logger.debug("torch not installed; seeded python/numpy only.")
    return seed


def get_device(prefer: Optional[str] = None) -> str:
    """Return 'cuda' or 'cpu'. Falls back to 'cpu' if torch is absent."""
    prefer = GNN_CONFIG.device if prefer is None else prefer
    try:
        import torch
        if prefer == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return prefer
    except ImportError:
        return "cpu"


def make_scored(index, scores: Sequence[float],
                community=None) -> pd.DataFrame:
    """Wrap per-node scores into the Phase 1 'scored' shape (a 'risk_score'
    column, higher = more suspicious, plus a 'community' column). This lets the
    frozen evaluate() score ANY model with identical logic."""
    df = pd.DataFrame({"risk_score": np.asarray(scores, dtype=float)},
                      index=list(index))
    if community is None:
        df["community"] = -1
    else:
        df["community"] = (pd.Series(community).reindex(df.index)
                           .fillna(-1).astype(int))
    return df


def evaluate_scores(index, scores: Sequence[float], edges: pd.DataFrame,
                    community=None, threshold: Optional[float] = None
                    ) -> EvalResult:
    """The one evaluation entry point for all models. Restricts to `index`
    (e.g. the shared TEST nodes) and delegates to the frozen Phase 1 evaluate()
    with Phase 1's k's, so Precision/Recall/F1/ROC-AUC/PR-AUC/P@k are computed
    by identical code for every model."""
    scored = make_scored(index, scores, community)
    return evaluate(scored, edges, threshold=threshold,
                    ks=GNN_CONFIG.precision_at_k)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    s1 = set_seed(); a = (random.random(), float(np.random.rand()))
    s2 = set_seed(); b = (random.random(), float(np.random.rand()))
    print("seed:", s1, "| deterministic RNG:", a == b)
    print("device:", get_device())