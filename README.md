# Cross-Border AML Detection using Explainable Graph Analytics and Graph Neural Networks

Detects money-laundering **rings** (not just individual fraudulent transactions)
by analysing the whole multi-currency transaction network: community detection,
round-trip cycle detection, centrality, and an explainable per-account risk score,
with an interactive Streamlit + PyVis investigator dashboard.

This repo is **Phase 1** (classic graph analytics), designed so the **Phase 2**
Graph Neural Network drops in on top of the same graph.

## Quickstart

```bash
pip install -r requirements.txt
python generate_sample_data.py     # writes sample_trans.csv (planted patterns)
python pipeline.py sample_trans.csv # run analytics in the terminal
streamlit run app.py                # launch the dashboard
```

On the bundled sample the pipeline surfaces the planted 4-account laundering
**ring** as the top-risk accounts and as its own detected community, with the
single round-trip cycle flagged and **zero** false-positive cycles.

## Using the real dataset

Download the **IBM Transactions for Anti-Money Laundering (AML)** dataset from
Kaggle (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`). Start with
`HI-Small_Trans.csv`. It already contains multiple currencies, cross-border
transfers, and eight labelled laundering typologies (fan-in, fan-out, cycle,
scatter-gather, stack, ...), so you get ground-truth labels for Phase 2.

```bash
python pipeline.py HI-Small_Trans.csv --max-nodes 20000
```

`--max-nodes` caps the graph to the largest component's highest-degree core so
the exact centralities stay fast while you develop. Remove it for full runs
(betweenness auto-switches to sampled approximation above 5k nodes).

## Files

| file | role |
|------|------|
| `generate_sample_data.py` | synthetic IBM-schema data with planted laundering patterns |
| `data_loader.py` | load CSV, unique node ids (bank+account), USD normalisation |
| `graph_builder.py` | weighted directed graph, parallel-edge aggregation |
| `graph_analytics.py` | Louvain communities, centrality (scale-guarded), suspicious cycles |
| `risk_scoring.py` | explainable rule-based account risk score |
| `pipeline.py` | end-to-end orchestration + terminal report |
| `app.py` | Streamlit + PyVis investigator dashboard |

## Design notes (worth putting in your writeup)

- **Rings, not rows.** Detection is at the network level, so coordinated
  behaviour that looks legitimate per-transaction becomes visible.
- **Cycles are filtered for conservation.** A loop only counts as suspicious if
  the amounts around it are roughly equal (round-tripping). This kills the flood
  of incidental cycles you get on dense real graphs.
- **Scale guards.** Parallel-edge aggregation + sampled betweenness above 5k
  nodes keep it runnable on the 500k-node HI-Small graph.
- **Explainable score.** Every account's risk breaks down into named
  contributions (cycle / betweenness / pagerank / multi-currency / velocity /
  fan-imbalance), shown in the dashboard inspector.

## Phase 2 — the GNN (the differentiator)

Rule-based scoring catches rings and hub/distributor controllers well, but
single-hop **leaf mules** are hard for hand-tuned rules. That is what the GNN
learns from node features + neighbourhood structure.

1. Build a `torch_geometric` graph from the same edges (reuse `graph_builder`).
2. Node features = the centrality/velocity/currency features already computed.
3. Train **GCN**, then **GAT**; frame IBM as edge classification (or Elliptic as
   node classification).
4. Benchmark against an **XGBoost** baseline on the same hand-engineered features
   — the "graph-aware vs tabular" comparison is the headline result.
5. Feed the GNN's fraud probability back into `risk_scoring` as one more signal,
   so the final score stays explainable.

---

## Phase 1 refactor (v2) — module map

| module | responsibility |
|--------|----------------|
| `config.py` | all tunable weights/thresholds (single source of truth) |
| `data_loader.py` | load CSV, unique node ids, USD normalisation |
| `graph_builder.py` | weighted directed graph, parallel-edge aggregation |
| `graph_analytics.py` | Louvain, centrality (scale-guarded), suspicious cycles |
| `risk_scoring.py` | explainable rule-based account risk (config-driven weights) |
| `typologies.py` | per-account typology tags (fan-out/in, hub, pass-through, cycle, bridge) |
| `explain.py` | human-readable "why this score" text + contribution % |
| `evaluation.py` | precision@k, ROC-AUC, PR-AUC, confusion matrix, FPR/FNR vs labels |
| `investigation.py` | counterparty tables + visualisation-only subgraph selection |
| `pipeline.py` | full-graph orchestration (analysis is NEVER capped) |
| `app.py` | tabbed dashboard: Network / Evaluation / Account Inspector |

### Key architectural rule
**Analysis always runs on the complete graph.** Node capping and filters live in
`investigation.viz_subgraph` and affect only what the network view *renders*.

### Evaluation & the honest baseline
`evaluation.py` scores the risk ranking against IBM's `Is Laundering` labels at
the account level (an account is suspicious if it touches any laundering txn).
On leaf-mule-heavy data, ROC-AUC can fall below 0.5 while precision@10 stays
high — rules catch rings/controllers but miss single-hop mules. That gap is the
motivation for **Phase 2 (GNN)**.

### Run the evaluation on real data
```bash
python pipeline.py HI-Small_sample.csv --eval
```

### Known limitations (be upfront in your writeup)
- IBM HI-Small has **no country/geography** — banks are numeric ids. True
  geographic maps require a synthetic bank→country mapping; currency-based
  cross-border proxies are honest, world maps are not.
- Exact betweenness is infeasible at 500k nodes → sampled above 5k.
- Rule-based scoring misses single-hop leaf mules (see Evaluation) → Phase 2.

### Not yet built (next increment)
Community investigation page, cycle-path detail + export, cross-border Sankey /
currency flows, PDF/CSV/HTML export suite, dark/light theming, 5M-row chunked
loading. Sequenced deliberately after evaluation confirms detection quality.