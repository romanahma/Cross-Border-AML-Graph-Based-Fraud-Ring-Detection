"""
config.py
---------
Single source of truth for tunable parameters. Import from here instead of
hard-coding magic numbers across modules (req. #14/#15).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass(frozen=True)
class RiskWeights:
    """Weights for the explainable rule-based risk score (must sum to ~1.0)."""
    in_cycle: float = 0.30       # round-trip / layering (strongest signal)
    betweenness: float = 0.18    # pass-through hubs (scatter-gather)
    pagerank: float = 0.14       # controlling / hub accounts
    multi_currency: float = 0.12  # cross-border layering
    velocity: float = 0.10       # high transaction throughput
    fan_imbalance: float = 0.10  # pure distributor / collector
    small_community: float = 0.06

    def as_dict(self) -> Dict[str, float]:
        return {
            "in_cycle": self.in_cycle,
            "betweenness": self.betweenness,
            "pagerank": self.pagerank,
            "multi_currency": self.multi_currency,
            "velocity": self.velocity,
            "fan_imbalance": self.fan_imbalance,
            "small_community": self.small_community,
        }


@dataclass(frozen=True)
class Config:
    # --- analysis (ALWAYS runs on the full graph; never capped) -----------
    exact_centrality_limit: int = 5000   # above this, betweenness is sampled
    betweenness_sample_k: int = 500
    cycle_max_len: int = 6
    cycle_min_len: int = 3               # skip trivial reciprocal A<->B pairs
    cycle_max_count: int = 2000
    cycle_amount_cv: float = 0.40        # round-trip amount-consistency cutoff

    # --- visualisation only (capping the DISPLAY, not the analysis) -------
    viz_max_nodes: int = 400             # nodes rendered in the network view
    viz_focus_accounts: int = 15         # seed the view from top-N riskiest

    # --- evaluation -------------------------------------------------------
    risk_threshold: float = 40.0         # score >= this => predicted suspicious
    precision_at_k: tuple = (10, 25, 50, 100)

    # --- typology thresholds (percentile-based, 0..1) ---------------------
    hub_degree_pct: float = 0.99
    fan_min_degree: int = 8
    fan_ratio: float = 0.8               # out/(in+out) >= this => fan-out

    weights: RiskWeights = field(default_factory=RiskWeights)


CONFIG = Config()