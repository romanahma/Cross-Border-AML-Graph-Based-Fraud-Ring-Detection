"""
gnn/build_pyg_data.py
---------------------
Stage 1: turn the frozen Phase 1 graph + features into a PyTorch Geometric
`Data` object with:
    x           node feature matrix (from gnn.features, canonical node order)
    edge_index  DIRECTED transaction edges (no reverse edges added here)
    y           node labels from Phase 1 account_ground_truth() ONLY

Reverse edges are intentionally NOT stored; they are added later at model time
via a configurable flag, so the persisted graph stays faithful to the real
directed money flow.
"""
from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import torch
from torch_geometric.data import Data

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation import account_ground_truth               # frozen Phase 1
from gnn.features import (build_node_features, NodeFeatures,
                          NUMERICAL_BASE, TYPOLOGY_VOCAB)

logger = logging.getLogger("gnn")


def expected_feature_names() -> List[str]:
    """Canonical feature-name list, computable WITHOUT running the pipeline
    (used for cache keys). Must match what gnn.features actually produces."""
    return (list(NUMERICAL_BASE) + ["community_size"]
            + [f"is_{t}" for t in TYPOLOGY_VOCAB])


def feature_version(standardize: bool | None = None) -> str:
    """Short hash of the feature spec; changes whenever features change, so a
    stale cache is never silently reused."""
    from gnn.config import GNN_CONFIG
    standardize = GNN_CONFIG.standardize if standardize is None else standardize
    key = ",".join(expected_feature_names()) + f"|std={standardize}"
    return hashlib.md5(key.encode()).hexdigest()[:8]


def build_data(run_result: dict) -> Tuple[Data, NodeFeatures]:
    """Build a directed PyG `Data` object from a Phase 1 `pipeline.run()` dict."""
    nf = build_node_features(run_result)
    node_index = nf.node_index
    pos = {n: i for i, n in enumerate(node_index)}

    # --- labels y (ONLY use of Is Laundering) -----------------------------
    y_series = account_ground_truth(run_result["edges"], node_index)
    y = torch.tensor(y_series.astype(int).to_numpy(), dtype=torch.long)

    # --- directed edge_index in canonical node order ----------------------
    G = run_result["graph"]
    src = [pos[u] for u, _ in G.edges()]
    dst = [pos[v] for _, v in G.edges()]
    edge_index = torch.tensor([src, dst], dtype=torch.long)

    x = torch.from_numpy(nf.x)  # float32, rows aligned to node_index

    data = Data(x=x, edge_index=edge_index, y=y)
    data.num_nodes = x.shape[0]
    # metadata for traceability / alignment (non-tensor, stored as attributes)
    data.node_index = node_index
    data.feature_names = nf.feature_names
    data.feature_version = feature_version()

    # consistency guard: produced features must match the expected spec
    assert nf.feature_names == expected_feature_names(), \
        "feature_names drifted from expected spec"

    logger.info("PyG Data: %d nodes, %d directed edges, %d positive labels, "
                "x=%s", data.num_nodes, edge_index.shape[1], int(y.sum()),
                tuple(x.shape))
    return data, nf


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from pipeline import run
    data, _ = build_data(run("sample_trans.csv"))
    print(data)
    print("feature_version:", data.feature_version)
    print("positives:", int(data.y.sum()), "/", data.num_nodes)