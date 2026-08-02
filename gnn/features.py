"""
gnn/features.py
---------------
Builds the node feature matrix `x` for the GNN from Phase 1 outputs ONLY.

Design constraints (approved):
  * Structural, label-free features only.
  * Community SIZE (not the arbitrary Louvain id) as the community signal.
  * NEVER include `risk_score`, the `why_*` rule components, or anything derived
    from `Is Laundering` (fair comparison + no leakage).
  * Numerical features z-scored; typologies one-hot encoded.
  * Hard leakage assertions, NaN/inf checks, and feature statistics.

Feature set (13 dims, fixed and dataset-independent):
  numerical (7, standardized): in_degree, out_degree, in_weight, out_weight,
                               pagerank, betweenness, community_size
  one-hot   (6):               is_bridge, is_fan_in, is_fan_out, is_hub,
                               is_in_cycle, is_pass_through

Node ordering is the CANONICAL sorted node order, reused by build_pyg_data.py
and the labels, so `x`, `edge_index` and `y` are always aligned.
"""
from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logger = logging.getLogger("gnn")

# Raw structural node columns exposed by Phase 1 (label-free).
NUMERICAL_BASE = ["in_degree", "out_degree", "in_weight", "out_weight",
                  "pagerank", "betweenness"]
# Fixed typology vocabulary (keeps feature dimensionality stable across slices).
TYPOLOGY_VOCAB = ("bridge", "fan_in", "fan_out", "hub", "in_cycle", "pass_through")

# Any feature name containing one of these is a leakage / unfairness risk.
FORBIDDEN_SUBSTRINGS = ("risk_score", "why_", "launder", "is_laundering",
                        "laundering", "label")


@dataclass
class NodeFeatures:
    x: np.ndarray                    # (n_nodes, n_features) float32
    feature_names: List[str]
    node_index: List[str]            # canonical sorted node order
    numerical_names: List[str]
    means: Dict[str, float] = field(default_factory=dict)  # for inference reuse
    stds: Dict[str, float] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.x.shape[0]

    @property
    def n_features(self) -> int:
        return self.x.shape[1]

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.x, index=self.node_index,
                            columns=self.feature_names)


def _assert_no_leakage(feature_names: List[str]) -> None:
    for name in feature_names:
        low = name.lower()
        bad = [s for s in FORBIDDEN_SUBSTRINGS if s in low]
        if bad:
            raise AssertionError(
                f"Leakage/unfairness: feature '{name}' matches forbidden "
                f"term(s) {bad}. Model inputs must be structural & label-free.")
    # Raw Louvain id must never be a feature (only community_size is allowed).
    if "community" in feature_names:
        raise AssertionError("Raw 'community' id must not be a feature; use "
                             "'community_size' instead.")


def build_node_features(run_result: dict, standardize: bool | None = None
                        ) -> NodeFeatures:
    """Assemble `x` from a Phase 1 `pipeline.run()` result dict."""
    from gnn.config import GNN_CONFIG
    standardize = GNN_CONFIG.standardize if standardize is None else standardize

    G = run_result["graph"]
    scored = run_result["scored"]
    communities = run_result["communities"]
    typologies = run_result["typologies"]

    node_index = sorted(G.nodes())  # canonical, deterministic ordering

    # --- guard: any unknown typology tag => fail loud (vocab drift) --------
    seen = set()
    for tags in typologies.values():
        seen.update(tags)
    unknown = seen - set(TYPOLOGY_VOCAB)
    if unknown:
        raise AssertionError(f"Unknown typology tag(s) {sorted(unknown)} not in "
                             f"fixed vocab {TYPOLOGY_VOCAB}; update the vocab.")

    # --- numerical block --------------------------------------------------
    num = scored.loc[node_index, NUMERICAL_BASE].astype(float).copy()
    comm = pd.Series(communities)
    comm_size = comm.map(comm.value_counts())
    num["community_size"] = comm_size.reindex(node_index).astype(float).values
    numerical_names = NUMERICAL_BASE + ["community_size"]

    if not np.isfinite(num.values).all():
        raise AssertionError("NaN/inf in raw numerical features before scaling.")

    means, stds = {}, {}
    if standardize:
        for c in numerical_names:
            mu, sd = float(num[c].mean()), float(num[c].std(ddof=0))
            means[c], stds[c] = mu, sd
            # zero-variance guard: constant feature -> centered zeros
            num[c] = 0.0 if sd == 0 else (num[c] - mu) / sd

    # --- one-hot typology block ------------------------------------------
    onehot = pd.DataFrame(index=node_index)
    for t in TYPOLOGY_VOCAB:
        onehot[f"is_{t}"] = [1.0 if t in typologies.get(n, ()) else 0.0
                             for n in node_index]

    feat = pd.concat([num, onehot], axis=1)
    feature_names = list(feat.columns)

    _assert_no_leakage(feature_names)

    x = feat.to_numpy(dtype=np.float32)
    if not np.isfinite(x).all():
        raise AssertionError("NaN/inf present in final feature matrix.")

    logger.info("Built node features: %d nodes x %d features",
                x.shape[0], x.shape[1])
    return NodeFeatures(x=x, feature_names=feature_names, node_index=node_index,
                        numerical_names=numerical_names, means=means, stds=stds)


def feature_stats(nf: NodeFeatures) -> pd.DataFrame:
    """Per-feature mean/std/min/max/#NaN for verification."""
    df = nf.to_frame()
    return pd.DataFrame({
        "mean": df.mean(), "std": df.std(ddof=0),
        "min": df.min(), "max": df.max(),
        "n_nan": df.isna().sum(),
    }).round(4)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from pipeline import run
    nf = build_node_features(run("sample_trans.csv"))
    print(f"x shape: {nf.x.shape}  dtype: {nf.x.dtype}")
    print(f"features ({nf.n_features}): {nf.feature_names}")
    print("\nfeature statistics:")
    print(feature_stats(nf).to_string())