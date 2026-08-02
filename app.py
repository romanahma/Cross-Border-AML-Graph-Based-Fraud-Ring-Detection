"""
app.py  -  Cross-Border AML investigator dashboard (Phase 1)
------------------------------------------------------------
Run:  streamlit run app.py

Design principle (req. #1): the FULL graph is always analysed. The node cap and
filters affect ONLY what the network view renders, never the analysis or scores.

Tabs:  Network  |  Evaluation  |  Account Inspector
"""
from __future__ import annotations

import os
import tempfile

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network

from pipeline import run
from config import CONFIG
from graph_analytics import cycle_node_set
from risk_scoring import top_risky_communities
from evaluation import evaluate, METRIC_HELP
from investigation import neighbor_table, viz_subgraph
from explain import explain_account, explanation_markdown
from typologies import typology_summary

st.set_page_config(page_title="Cross-Border AML", layout="wide")

PALETTE = ["#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
           "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9A6324",
           "#800000", "#aaffc3", "#808000", "#000075", "#a9a9a9"]


@st.cache_data(show_spinner="Analysing the FULL transaction graph...")
def analyse(path: str):
    res = run(path)
    scored, edges, cycles = res["scored"], res["edges"], res["cycles"]
    edge_list = [(u, v, d["weight"], d["count"], d["launder"])
                 for u, v, d in res["graph"].edges(data=True)]
    return scored, edges, cycles, edge_list, res["typologies"]


def render_network(scored, edge_list, keep, cyc_nodes):
    net = Network(height="600px", width="100%", bgcolor="#111", font_color="#eee",
                  directed=True)
    net.barnes_hut(gravity=-8000, spring_length=120)
    for node in keep:
        if node not in scored.index:
            continue
        row = scored.loc[node]
        risk, comm = float(row["risk_score"]), int(row["community"])
        color = PALETTE[comm % len(PALETTE)]
        border = "#ff0000" if node in cyc_nodes else color
        net.add_node(node, label=node.split("_")[-1][:6],
                     title=f"{node}\nrisk={risk:.1f} community={comm}\n{row['typologies']}",
                     color={"background": color, "border": border},
                     borderWidth=3 if node in cyc_nodes else 1, size=12 + risk / 4)
    for u, v, w, c, launder in edge_list:
        if u in keep and v in keep:
            net.add_edge(u, v, value=float(w),
                         color="#ff3b3b" if launder else "#555",
                         title=f"${w:,.0f} / {c} txns")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".html")
    net.save_graph(tmp.name)
    with open(tmp.name) as f:
        components.html(f.read(), height=620)


# ============================ data selection ==============================
st.title("Cross-Border AML — Graph Fraud Ring Detection")
st.caption("Full-graph analytics: communities, round-trip cycles, centrality, "
           "typologies and an explainable risk score. Capping affects the view "
           "only — never the analysis.")

with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Transaction CSV (IBM-AML schema)", type="csv")
    local_path = st.text_input("…or path to a local CSV",
                               help="Bypasses the 200MB upload limit.")
    st.markdown("---")
    st.header("View controls (visualisation only)")
    viz_max = st.slider("Max nodes to render", 50, 1500, CONFIG.viz_max_nodes, 50)
    min_risk = st.slider("Hide nodes below risk", 0, 100, 0, 5)
    laundering_only = st.checkbox("Show only laundering edges", value=False)
    suspicious_only = st.checkbox("Show only suspicious nodes", value=False)

if local_path and os.path.exists(local_path):
    path = local_path; st.sidebar.success(f"Reading: {local_path}")
elif local_path:
    st.error(f"Path not found: {local_path}"); st.stop()
elif up is not None:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    tmp.write(up.getvalue()); tmp.flush(); path = tmp.name
else:
    path = "sample_trans.csv"
    st.info("No file provided — using bundled sample_trans.csv (planted patterns).")

scored, edges, cycles, edge_list, typologies = analyse(path)
cyc_nodes = cycle_node_set(cycles)

# KPI row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Accounts (full)", f"{len(scored):,}")
k2.metric("Account pairs", f"{len(edge_list):,}")
k3.metric("Communities", f"{scored['community'].nunique():,}")
k4.metric("Round-trip cycles", f"{len(cycles):,}")
k5.metric("Cycle accounts", f"{len(cyc_nodes):,}")

tab_net, tab_eval, tab_acct = st.tabs(
    ["🕸 Network", "📊 Evaluation", "🔍 Account Inspector"])

# ------------------------------- NETWORK ----------------------------------
with tab_net:
    c1, c2 = st.columns([3, 2])
    with c1:
        st.subheader("Transaction network (riskiest neighbourhoods)")
        focus = list(scored.head(CONFIG.viz_focus_accounts).index)
        keep = viz_subgraph(scored, edge_list, focus, max_nodes=viz_max,
                            min_risk=min_risk, suspicious_only=suspicious_only,
                            laundering_only=laundering_only, cycle_nodes=cyc_nodes)
        st.caption(f"Rendering {len(keep):,} of {len(scored):,} analysed nodes. "
                   "Size = risk · colour = community · red border = cycle · "
                   "red edge = laundering.")
        render_network(scored, edge_list, keep, cyc_nodes)
    with c2:
        st.subheader("Typologies detected")
        ts = typology_summary(typologies)
        if not ts.empty:
            st.bar_chart(ts)
        st.subheader("Top risky accounts")
        st.dataframe(scored[["risk_score", "community", "typologies"]].head(15),
                     use_container_width=True)
        st.subheader("Top risky communities")
        st.dataframe(top_risky_communities(scored), use_container_width=True)

# ------------------------------ EVALUATION --------------------------------
with tab_eval:
    st.subheader("Detection performance vs `Is Laundering`")
    ev = evaluate(scored, edges)
    if not ev.has_labels:
        st.warning("No laundering labels in this data slice — evaluation needs "
                   "rows with Is Laundering == 1.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("ROC-AUC", f"{ev.roc_auc:.3f}", help=METRIC_HELP["roc_auc"])
        m2.metric("PR-AUC", f"{ev.pr_auc:.3f}", help=METRIC_HELP["pr_auc"])
        m3.metric("Laundering accts", f"{ev.n_suspicious:,}")
        m4.metric("Base rate", f"{ev.base_rate:.2%}")

        st.markdown("**Precision@k** — " + METRIC_HELP["precision_at_k"])
        st.dataframe(pd.DataFrame(
            {"k": list(ev.precision_at_k), "precision":
             [f"{v:.1%}" for v in ev.precision_at_k.values()]}),
            hide_index=True, use_container_width=True)

        st.markdown(f"**At risk threshold {ev.threshold:.0f}**")
        t1, t2, t3, t4, t5 = st.columns(5)
        t1.metric("Precision", f"{ev.precision:.1%}", help=METRIC_HELP["precision"])
        t2.metric("Recall", f"{ev.recall:.1%}", help=METRIC_HELP["recall"])
        t3.metric("F1", f"{ev.f1:.2f}", help=METRIC_HELP["f1"])
        t4.metric("FPR", f"{ev.fpr:.1%}", help=METRIC_HELP["fpr"])
        t5.metric("FNR", f"{ev.fnr:.1%}", help=METRIC_HELP["fnr"])

        st.markdown("**Confusion matrix**")
        cm = pd.DataFrame([[ev.tn, ev.fp], [ev.fn, ev.tp]],
                          index=["Actual clean", "Actual laundering"],
                          columns=["Pred clean", "Pred suspicious"])
        st.dataframe(cm, use_container_width=True)

        with st.expander(f"Misclassified accounts ({len(ev.misclassified):,})"):
            st.dataframe(ev.misclassified, use_container_width=True)

        if ev.roc_auc < 0.5:
            st.info("ROC-AUC below 0.5 usually means most labelled accounts are "
                    "single-hop leaf mules that structural rules score low — "
                    "the precise gap the Phase 2 GNN is designed to close.")

# --------------------------- ACCOUNT INSPECTOR ----------------------------
with tab_acct:
    st.subheader("Account inspector")
    # Scalability: a selectbox over 150k+ accounts lags badly. Offer the
    # riskiest accounts by default and let the user type any id to look up.
    n_options = min(len(scored), 2000)
    options = scored.head(n_options).index.tolist()
    st.caption(f"Dropdown lists the {n_options:,} riskiest accounts; "
               "use the box below to inspect any other account id.")
    sel = st.selectbox("Select an account", options=options, index=0)
    typed = st.text_input("…or paste any account id")
    if typed:
        if typed in scored.index:
            sel = typed
        else:
            st.warning(f"Account id not found: {typed}")
    if sel:
        row = scored.loc[sel]
        a, b, c = st.columns(3)
        a.metric("Risk score", f"{row['risk_score']:.1f}")
        b.metric("Community", int(row["community"]))
        c.metric("In / Out degree",
                 f"{int(row['in_degree'])} / {int(row['out_degree'])}")

        st.markdown(explanation_markdown(
            explain_account(row, typologies.get(sel, []))))

        st.markdown("---")
        st.markdown("**Counterparties**")
        nt = neighbor_table(sel, edges, scored)
        if nt.empty:
            st.write("No counterparties.")
        else:
            q = st.text_input("Filter counterparties by account id contains…", "")
            show = nt[nt.index.str.contains(q, case=False)] if q else nt
            only_susp = st.checkbox("Only laundering-linked counterparties")
            if only_susp:
                show = show[show["laundering_edge"] == 1]
            st.dataframe(show, use_container_width=True, height=400)
            st.caption(f"{len(show):,} of {len(nt):,} counterparties shown.")