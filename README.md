<div align="center">

# 🕸️ Cross-Border AML — Graph-Based Fraud Ring Detection

**Detecting organised money-laundering *networks* — not just individual transactions —
across multi-currency, cross-border financial graphs.**

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13-ee4c2c.svg)](https://pytorch.org/)
[![PyG](https://img.shields.io/badge/PyTorch_Geometric-2.8-3C2179.svg)](https://pyg.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.3-017CEE.svg)](https://xgboost.ai/)
[![NetworkX](https://img.shields.io/badge/NetworkX-3.6-orange.svg)](https://networkx.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](#license)

</div>

---

## Overview

Traditional fraud detection scores transactions **one at a time**, so it misses criminal
*rings* that deliberately split money across many accounts, banks, currencies and
countries to stay below reporting thresholds. This project reframes Anti-Money-Laundering
(AML) as a **graph problem**: every account is a node, every transaction a directed edge,
and laundering shows up as *structure* — cycles, fan-outs, pass-through hubs and tight
communities.

It is built in two rigorously-separated phases:

- **Phase 1 — Graph-analytics baseline (frozen).** An explainable, rule-based system:
  Louvain communities, centrality, round-trip cycle detection, typology tagging and a
  transparent risk score, served through an interactive investigator dashboard. Audited,
  ablated and reproducible.
- **Phase 2 — Learned models.** A supervised layer (GCN, GAT, and an XGBoost baseline)
  built *on top of* the frozen Phase 1 graph and features, with a single unified,
  leakage-free evaluation comparing all four models on one identical held-out test set.

> **Headline result:** the learned layer cuts the rule-based baseline's false-negative
> rate from **89.8% → 25.1%** (recall **0.10 → 0.75**). The full research finding — including
> *why the GNNs lose to XGBoost* — is in [Research Results](#research-results).

---

## Features

- **Network-level detection** — finds coordinated fraud *rings*, not isolated transactions.
- **Multi-currency normalisation** — every amount converted to a common currency before analysis.
- **Community detection** — Louvain clustering surfaces candidate laundering groups.
- **Round-trip cycle detection** — amount-conserving loops (layering signature), filtered to suppress incidental cycles.
- **Centrality & typologies** — PageRank, betweenness, and automatic tagging of fan-in / fan-out / hub / pass-through / bridge / in-cycle accounts.
- **Explainable risk scoring** — every score decomposes into human-readable reasons and feature contributions.
- **Evaluation suite** — Precision@k, ROC-AUC, PR-AUC, confusion matrix, FPR/FNR against ground-truth labels.
- **Interactive dashboard** — Streamlit + PyVis network view, account inspector, and live evaluation tab.
- **GNN layer (Phase 2)** — GCN & GAT with a shared, deterministic, config-driven trainer.
- **Reproducible by construction** — fixed seeds, deterministic algorithms, cached artifacts; verified bit-identical across runs.

---

## Architecture

Phase 1 is **frozen and read-only**; Phase 2 (`gnn/`) imports it as a library. Every
dependency edge points `gnn/ → phase1`, never the reverse.

```mermaid
flowchart LR
    subgraph P1["Phase 1 — Graph Analytics (FROZEN)"]
        DL[data_loader] --> GB[graph_builder] --> GA[graph_analytics]
        GA --> RS[risk_scoring] --> PL[pipeline]
        TY[typologies] --> PL
        EV[evaluation]
        APP[Streamlit dashboard]
    end
    subgraph P2["Phase 2 — Learned Models (gnn/)"]
        FEAT[features] --> PYG[build_pyg_data] --> DS[datasets]
        DS --> TRN[train: GCN/GAT]
        DS --> XGB[train_xgboost]
        TRN --> GEV[evaluate] 
        XGB --> GEV
        GEV --> INF[inference]
    end
    PL --> FEAT
    EV -. reused by .- GEV
    P2 -. depends on .-> P1
```

**Module map:** `data_loader · graph_builder · graph_analytics · risk_scoring · typologies ·
pipeline · evaluation · app` (Phase 1) and `gnn/{config, utils, features, build_pyg_data,
datasets, models, train, train_xgboost, evaluate, inference}` (Phase 2).

---

## Dataset

**IBM "Transactions for Anti-Money Laundering (AML)"** (synthetic, Kaggle: `ealtman2019`),
**HI-Small** variant.

- ~5M transactions across multiple currencies and banks, with eight labelled laundering
  typologies (fan-in, fan-out, cycle, scatter-gather, stack, …) and an `Is Laundering` flag.
- **Evaluation slice:** to study detection quality under a workable class balance, a
  laundering-enriched slice is generated (`prep_real_data.py --keep-all-laundering`):
  **153,299 accounts · 118,210 account-pairs · 6,357 laundering accounts (4.15% base rate)**.
  (The natural base rate is ~0.1%; both should be reported when quoting numbers.)
- **Known limitation:** the dataset has **no geographic/country field** — banks are numeric
  IDs. "Cross-border" is inferred from currency/bank differences; a true geographic map is
  not possible without a synthetic country mapping.

> The raw dataset is **not** committed. Download `HI-Small_Trans.csv` from Kaggle and run
> `prep_real_data.py` to create the evaluation slice.

---

## Models

| Model | Type | Uses graph structure? | Role |
|---|---|---|---|
| **Rule-based** | Unsupervised heuristics | ✅ (global) | Phase 1 frozen baseline |
| **XGBoost** | Gradient-boosted trees | ❌ (features only) | Tabular baseline |
| **GCN** | Graph Convolutional Net | ✅ (message passing) | Learned graph model |
| **GAT** | Graph Attention Net | ✅ (attention) | Learned graph model |

All learned models share the **same 13 node features** (degrees, in/out weight, PageRank,
betweenness, community size, 6 typology one-hots), the **same** stratified 60/20/20 split,
and the **same** frozen evaluation code. `risk_score` and any `Is Laundering`-derived value
are excluded from model inputs (fairness + no leakage).

---

## Results

Unified comparison on the **identical held-out test set** (30,660 accounts; enriched slice).
**Best per column in bold.**

| Model | ROC-AUC | PR-AUC | P@10 | P@25 | P@50 | P@100 | Recall | F1 | FPR | **FNR** |
|---|---|---|---|---|---|---|---|---|---|---|
| Rule-based | 0.473 | 0.068 | 1.00 | 0.80 | 0.44 | 0.32 | 0.102 | 0.094 | **0.047** | 0.898 |
| **XGBoost** | **0.829** | **0.326** | 1.00 | **1.00** | **0.96** | **0.91** | **0.749** | 0.185 | 0.274 | **0.251** |
| GCN | 0.763 | 0.286 | 0.80 | 0.84 | 0.66 | 0.72 | 0.548 | **0.197** | 0.174 | 0.452 |
| GAT | 0.673 | 0.198 | 0.60 | 0.60 | 0.58 | 0.69 | 0.355 | 0.164 | 0.129 | 0.645 |

- **False-negative rate: 89.8% → 25.1%** and **recall 0.10 → 0.75** (XGBoost vs rule-based).
- Ranking order on every ranking metric: **XGBoost > GCN > GAT > Rule-based**.
- Threshold metrics are at an untuned 0.5 cutoff; the fair comparison is the ranking metrics
  (ROC-AUC, PR-AUC, P@k), where XGBoost's **P@25 = 1.00 / P@50 = 0.96** mean a near-pure
  top-50 investigator queue.

> *(Phase 1's standalone precision on the full slice is higher — P@50 ≈ 0.98 — because it
> ranks over all 153k accounts; the table above evaluates every model on the same 20%
> test split, which is the apples-to-apples comparison.)*

---

## Installation

```bash
git clone https://github.com/<your-username>/cross-border-aml.git
cd cross-border-aml

# Phase 1
pip install -r requirements.txt

# Phase 2 (GNN + XGBoost)
pip install -r gnn/requirements.txt
```
Requires Python 3.11+. GPU optional (CUDA auto-detected; CPU fully supported).

---

## Usage

**Phase 1 — analytics & dashboard**
```bash
# prepare a labelled evaluation slice from the raw Kaggle file
python prep_real_data.py HI-Small_Trans.csv --keep-all-laundering --normal 300000

# run the pipeline with evaluation
python pipeline.py HI-Small_lp.csv --eval

# launch the interactive investigator dashboard
streamlit run app.py
```

**Phase 2 — train, compare, infer**
```bash
# train GCN and GAT (deterministic, early-stopped, checkpointed)
python -m gnn.train --data HI-Small_lp.csv --model both

# unified 4-model comparison on one held-out test set
python -m gnn.evaluate --data HI-Small_lp.csv --save gnn/results/comparison.csv

# score every account with a trained model / query one account
python -m gnn.inference --checkpoint gnn/checkpoints/gcn_best.pt \
    --data HI-Small_lp.csv --account 1490_80CA272D0
```

---

## Research Results

**Finding:** on real, extremely sparse cross-border AML transaction graphs, a
gradient-boosted model on graph-derived node features **substantially beats** the
rule-based baseline (FNR 90% → 25%, recall 0.10 → 0.75) — while **graph neural networks
(GCN, GAT) underperform that tabular model**, and GAT underperforms GCN.

**Why (mechanistic, evidence-backed):**

1. **The graph is a fragmented forest.** 153,299 nodes / 118,210 edges → average degree
   ≈ **1.5**, with **38,448 communities** (~4 nodes each). Message passing aggregates
   neighbours; when most nodes have ~1 neighbour, there is almost nothing to aggregate.
2. **Signal is per-node and already engineered.** PageRank, betweenness, community size
   and typology flags are hand-crafted graph summaries. XGBoost exploits them directly;
   GCN/GAT *dilute* them by averaging each node with its uninformative neighbours
   (over-smoothing on sparse graphs). GAT suffers most — attention needs neighbours to
   attend to, and many nodes have no in-edges.
3. **Scope of the claim.** This is **not** "graphs don't help AML." It is: *given strong
   hand-engineered graph features, learned message-passing adds no further value on a
   sparse fragmented graph and can hurt via dilution.*

A clean negative result with a clear mechanism is a genuine contribution, and is consistent
with a real strand of AML literature where gradient boosting on graph features is a hard
baseline to beat.

---

## Future Work

- **Edge-feature GNNs (V2):** add amount / count / currency to message passing.
- **Isolate structural lift:** compare GNN vs XGBoost on *non-graph* features only, to test whether structure helps when it isn't pre-encoded.
- **Inductive scoring:** GraphSAGE with persisted scalers for genuinely unseen accounts (real-time deployment).
- **Explainability:** GNNExplainer / attention-weight analysis for flagged accounts.
- **Streaming:** Kafka / Spark for real-time transaction monitoring.
- **LLM investigation summaries** for compliance officers.
- **Cross-border geo layer** (only with an explicit synthetic bank→country mapping).

---

## Citation

If you use this work, please cite the repository and the underlying dataset.

```bibtex
@software{ahmad_crossborder_aml_2026,
  author  = {Roman Ahmad},
  title   = {Cross-Border AML: Graph-Based Fraud Ring Detection},
  year    = {2026},
  url     = {https://github.com/<your-username>/cross-border-aml}
}
```
Dataset: IBM *Transactions for Anti-Money Laundering (AML)* (E. Altman et al.),
available on Kaggle (`ealtman2019`).

---

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE).

<div align="center">
<sub>Built by Roman Ahmad · Graph analytics + GNNs for financial crime detection</sub>
</div>