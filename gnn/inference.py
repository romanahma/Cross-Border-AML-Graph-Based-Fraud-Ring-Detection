"""
gnn/inference.py
----------------
Load a trained GCN/GAT checkpoint and produce deterministic per-account fraud
probabilities, queryable by account id.

The graph and features are rebuilt with the existing Phase 1 pipeline + Phase 2
feature builder (via gnn.datasets.load_or_build), so inference sees exactly the
same inputs as training. Phase 1 is never modified.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from gnn.config import GNN_CONFIG
from gnn.utils import set_seed, get_device
from gnn.models import build_model
from gnn.datasets import load_or_build
from gnn.build_pyg_data import feature_version

logger = logging.getLogger("gnn")


class FraudScorer:
    """Scores every account with a trained GNN checkpoint; query by account id."""

    def __init__(self, checkpoint: str, data=None, data_path: Optional[str] = None):
        set_seed(GNN_CONFIG.seed)
        self.device = get_device()

        ckpt = torch.load(checkpoint, weights_only=False, map_location=self.device)
        self.model_name = ckpt["model_name"]
        self.in_channels = int(ckpt["in_channels"])
        self.ckpt_feature_version = ckpt.get("feature_version")

        if data is None:
            if data_path is None:
                raise ValueError("provide either `data` or `data_path`")
            data = load_or_build(data_path)
        self.data = data

        # feature-spec compatibility guard
        cur_fv = feature_version()
        if self.ckpt_feature_version not in (None, cur_fv):
            raise ValueError(
                f"feature_version mismatch: checkpoint={self.ckpt_feature_version} "
                f"vs current={cur_fv}. Retrain or rebuild features.")
        if self.in_channels != int(data.x.shape[1]):
            raise ValueError(
                f"feature dim mismatch: checkpoint={self.in_channels} "
                f"vs data={int(data.x.shape[1])}")

        self.model = build_model(self.model_name, self.in_channels)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

        self.scores = self._score_all()   # pd.Series indexed by account id

    def _score_all(self) -> pd.Series:
        d = self.data
        edge_index = (to_undirected(d.edge_index, num_nodes=d.num_nodes)
                      if getattr(self.model, "symmetrize_edges", False)
                      else d.edge_index)
        with torch.no_grad():
            logits = self.model(d.x.to(self.device), edge_index.to(self.device))
            prob = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
        return pd.Series(prob, index=list(d.node_index), name="fraud_probability")

    # --- query API --------------------------------------------------------
    def query(self, account_id: str) -> float:
        """Fraud probability for one account. Raises KeyError if unknown."""
        if account_id not in self.scores.index:
            raise KeyError(f"account '{account_id}' not in scored graph "
                           f"({len(self.scores):,} accounts)")
        return float(self.scores.loc[account_id])

    def get(self, account_id: str, default: Optional[float] = None):
        """Safe lookup: returns `default` instead of raising for unknown ids."""
        try:
            return self.query(account_id)
        except KeyError:
            return default

    def top_k(self, k: int = 20) -> pd.Series:
        return self.scores.nlargest(k)

    def to_frame(self) -> pd.DataFrame:
        df = self.scores.sort_values(ascending=False).to_frame()
        df["rank"] = np.arange(1, len(df) + 1)
        return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data", default="sample_trans.csv")
    ap.add_argument("--account", default=None, help="query a single account id")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--save", default=None, help="optional CSV of all scores")
    args = ap.parse_args()

    scorer = FraudScorer(args.checkpoint, data_path=args.data)
    print(f"model={scorer.model_name} | accounts scored={len(scorer.scores):,} "
          f"| device={scorer.device}")
    if args.account:
        print(f"{args.account}: fraud_probability={scorer.query(args.account):.4f}")
    else:
        print(f"\nTop {args.top} by fraud probability:")
        print(scorer.top_k(args.top).round(4).to_string())
    if args.save:
        scorer.to_frame().to_csv(args.save)
        print(f"saved: {args.save}")