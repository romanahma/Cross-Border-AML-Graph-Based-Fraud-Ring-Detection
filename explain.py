"""
explain.py
----------
Turns the numeric risk breakdown (the `why_*` contribution columns produced by
risk_scoring) plus typology tags into a plain-English explanation an
investigator can read (req. #8).

Output for one account:
  * a headline risk band (High / Medium / Low)
  * bullet reasons, ordered by contribution
  * feature-contribution percentages (share of the total score)
"""
from __future__ import annotations

from typing import Dict, List

import pandas as pd

# Human phrasing for each scoring component.
REASON_TEXT = {
    "in_cycle": "appears in a suspicious round-trip cycle",
    "betweenness": "high betweenness — money routes through this account",
    "pagerank": "high PageRank — an influential / controlling account",
    "multi_currency": "cross-border activity across multiple currencies",
    "velocity": "high transaction velocity",
    "fan_imbalance": "one-directional flow (pure sender or receiver)",
    "small_community": "sits inside a small, tightly-knit community",
}

TYPOLOGY_TEXT = {
    "fan_out": "distributes funds to many accounts (fan-out)",
    "fan_in": "collects funds from many accounts (fan-in)",
    "pass_through": "pass-through / layering hop",
    "hub": "network hub / controller",
    "in_cycle": "member of a circular money flow",
    "bridge": "bridges two otherwise separate clusters",
}


def risk_band(score: float) -> str:
    if score >= 55:
        return "High"
    if score >= 35:
        return "Medium"
    return "Low"


def explain_account(row: pd.Series, typologies: List[str] | None = None) -> Dict:
    """Build a structured, human-readable explanation for one scored account."""
    contribs = {k.replace("why_", ""): float(row[k])
                for k in row.index if k.startswith("why_") and float(row[k]) > 0}
    total = sum(contribs.values()) or 1.0
    ordered = sorted(contribs.items(), key=lambda kv: kv[1], reverse=True)

    reasons = [REASON_TEXT.get(name, name) for name, _ in ordered]
    percentages = {name: round(val / total * 100, 1) for name, val in ordered}

    typ = typologies or []
    typ_phrases = [TYPOLOGY_TEXT.get(t, t) for t in typ]

    band = risk_band(float(row["risk_score"]))
    headline = f"{band} risk ({float(row['risk_score']):.1f}/100)"

    return {
        "headline": headline,
        "band": band,
        "reasons": reasons,
        "typologies": typ_phrases,
        "contribution_pct": percentages,
    }


def explanation_markdown(exp: Dict) -> str:
    """Render explain_account output as markdown for the dashboard/report."""
    lines = [f"**{exp['headline']}**"]
    if exp["typologies"]:
        lines.append("Patterns: " + ", ".join(exp["typologies"]))
    lines.append("")
    lines.append(f"{exp['band']} risk because it:")
    for r in exp["reasons"]:
        lines.append(f"- {r}")
    if exp["contribution_pct"]:
        lines.append("")
        lines.append("Feature contribution: " + ", ".join(
            f"{k} {v}%" for k, v in exp["contribution_pct"].items()))
    return "\n".join(lines)


if __name__ == "__main__":
    from pipeline import run
    from graph_analytics import cycle_node_set
    from typologies import tag_typologies
    r = run("sample_trans.csv")
    tags = tag_typologies(r["graph"], r["scored"], cycle_node_set(r["cycles"]))
    top = r["scored"].index[0]
    print(explanation_markdown(explain_account(r["scored"].loc[top], tags[top])))