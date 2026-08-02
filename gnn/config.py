"""
gnn/config.py
-------------
Phase 2 (GNN) configuration. Single source of truth for all GNN experiments.
Phase 1 stays completely untouched; we only *read* its frozen CONFIG.

Invocation-safe: the sys.path bootstrap below (repo root inserted at position 0)
makes the frozen Phase 1 modules importable and ensures the top-level name
`config` resolves to Phase 1's config.py, not this file, regardless of whether
you run `python -m gnn.config` or `python gnn/config.py` from the repo root.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config import CONFIG as PHASE1_CONFIG  # frozen Phase 1 config (read-only)


@dataclass(frozen=True)
class GNNConfig:
    # --- reproducibility --------------------------------------------------
    seed: int = 42
    device: str = "auto"                 # "auto" -> cuda if available else cpu

    # --- data split (IDENTICAL across Rule-based / XGBoost / GCN / GAT) ----
    train_frac: float = 0.60
    val_frac: float = 0.20
    test_frac: float = 0.20
    stratify: bool = True                # keep the positive rate in each split

    # --- features (V1: node features only; fair-comparison guardrails) -----
    standardize: bool = True             # z-score node features
    use_edge_attr: bool = False          # V1 = node features only (approved)
    use_risk_score_feature: bool = False # NEVER feed the rule output (fairness)

    # --- model (shared GCN/GAT hyperparameters, one trainer) --------------
    hidden_channels: int = 64
    num_layers: int = 2
    dropout: float = 0.5
    gat_heads: int = 8

    # --- training ---------------------------------------------------------
    lr: float = 0.01
    weight_decay: float = 5e-4
    max_epochs: int = 300
    patience: int = 30                   # early stopping on validation loss
    class_weight: str = "balanced"       # inverse-frequency weighting (imbalance)

    # --- evaluation -------------------------------------------------------
    prob_threshold: float = 0.5          # decision threshold for probability models
    # Reuse Phase 1's k's and rule threshold so the comparison table is 1:1.
    precision_at_k: tuple = field(
        default_factory=lambda: PHASE1_CONFIG.precision_at_k)
    rule_threshold: float = field(
        default_factory=lambda: PHASE1_CONFIG.risk_threshold)

    # --- caching (no hard-coded absolute paths; derived from repo root) ---
    cache_dir: str = field(default_factory=lambda: str(_ROOT / "gnn" / "cache"))

    def __post_init__(self):
        total = round(self.train_frac + self.val_frac + self.test_frac, 6)
        if total != 1.0:
            raise ValueError(f"split fractions must sum to 1.0, got {total}")


GNN_CONFIG = GNNConfig()


if __name__ == "__main__":
    import dataclasses
    print("Phase 1 CONFIG reachable:", PHASE1_CONFIG is not None)
    print("GNN_CONFIG:")
    for f in dataclasses.fields(GNN_CONFIG):
        print(f"  {f.name} = {getattr(GNN_CONFIG, f.name)}")