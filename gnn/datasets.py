"""
gnn/datasets.py
---------------
Deterministic, stratified train/val/test splits (60/20/20) shared by ALL models,
plus on-disk caching of the built PyG `Data` object.

Split guarantees:
  * fixed seed -> reproducible masks
  * stratified -> positive rate preserved in every split
  * disjoint   -> no node appears in two splits

Cache key includes the dataset filename + feature version + split config, so any
change to features or the split invalidates the cache automatically.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch_geometric.data import Data

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from pipeline import run                                    # frozen Phase 1
from gnn.config import GNN_CONFIG
from gnn.utils import set_seed
from gnn.build_pyg_data import build_data, feature_version

logger = logging.getLogger("gnn")


def make_splits(y: torch.Tensor, seed: int | None = None,
                fracs: Tuple[float, float, float] | None = None,
                stratify: bool | None = None
                ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return boolean (train, val, test) masks over the node order of `y`."""
    seed = GNN_CONFIG.seed if seed is None else seed
    stratify = GNN_CONFIG.stratify if stratify is None else stratify
    tr, va, te = fracs or (GNN_CONFIG.train_frac, GNN_CONFIG.val_frac,
                           GNN_CONFIG.test_frac)

    n = int(y.shape[0])
    idx = np.arange(n)
    y_np = y.cpu().numpy()
    strat = y_np if stratify else None

    # 1) peel off the test set
    trainval_idx, test_idx = train_test_split(
        idx, test_size=te, random_state=seed, stratify=strat)
    # 2) split remaining into train / val (val is va of the TOTAL)
    rel_val = va / (tr + va)
    strat2 = y_np[trainval_idx] if stratify else None
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=rel_val, random_state=seed, stratify=strat2)

    masks = []
    for ix in (train_idx, val_idx, test_idx):
        m = torch.zeros(n, dtype=torch.bool)
        m[ix] = True
        masks.append(m)
    return masks[0], masks[1], masks[2]


def _cache_path(dataset_name: str, fv: str) -> Path:
    fracs = (GNN_CONFIG.train_frac, GNN_CONFIG.val_frac, GNN_CONFIG.test_frac)
    key = (f"{dataset_name}|feat-{fv}|split-{fracs}|seed-{GNN_CONFIG.seed}"
           f"|strat-{GNN_CONFIG.stratify}")
    h = __import__("hashlib").md5(key.encode()).hexdigest()[:10]
    cdir = Path(GNN_CONFIG.cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    return cdir / f"pyg_{Path(dataset_name).stem}_{h}.pt"


def load_or_build(path: str, use_cache: bool = True) -> Data:
    """Build (or load from cache) the PyG `Data` with train/val/test masks."""
    set_seed(GNN_CONFIG.seed)
    dataset_name = os.path.basename(path)
    cpath = _cache_path(dataset_name, feature_version())

    if use_cache and cpath.exists():
        data = torch.load(cpath, weights_only=False)
        logger.info("Loaded cached PyG Data from %s", cpath)
        return data

    data, _ = build_data(run(path))
    tr, va, te = make_splits(data.y)
    data.train_mask, data.val_mask, data.test_mask = tr, va, te
    torch.save(data, cpath)
    logger.info("Built and cached PyG Data at %s", cpath)
    return data


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    d = load_or_build("sample_trans.csv")
    print(d)
    for name in ("train_mask", "val_mask", "test_mask"):
        m = getattr(d, name)
        print(f"  {name}: {int(m.sum())} nodes, "
              f"pos_rate={float(d.y[m].float().mean()):.4f}")