"""
evaluation.py
-------------
Scores the risk ranking against the IBM `Is Laundering` ground truth
(reqs. #5 and #6).

Ground truth is defined at the ACCOUNT level: an account is "suspicious" if it
appears as sender or receiver in ANY transaction labelled Is Laundering == 1.
The risk score is a continuous ranking, so we report:

  * ranking metrics that need no threshold: ROC-AUC, PR-AUC, precision@k
  * threshold metrics (at CONFIG.risk_threshold): precision, recall, F1,
    confusion matrix, false-positive rate, false-negative rate
  * coverage stats: how many laundering accounts exist / are caught

Every returned metric is documented in METRIC_HELP for display in the dashboard.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict

import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)

from config import CONFIG

logger = logging.getLogger(__name__)

METRIC_HELP: Dict[str, str] = {
    "roc_auc": "Probability a random laundering account outranks a random clean "
               "one. 0.5 = chance, 1.0 = perfect ranking.",
    "pr_auc": "Area under precision-recall curve. Better than ROC-AUC when "
              "laundering is rare (which it is, ~0.1%).",
    "precision_at_k": "Of the top-k riskiest accounts, the fraction truly "
                      "laundering. This is what an investigator with limited "
                      "time actually experiences.",
    "recall": "Of all laundering accounts, the fraction flagged at the chosen "
              "risk threshold.",
    "precision": "Of accounts flagged at the threshold, the fraction truly "
                 "laundering.",
    "f1": "Harmonic mean of precision and recall.",
    "fpr": "False-positive rate: clean accounts wrongly flagged / all clean.",
    "fnr": "False-negative rate: laundering accounts missed / all laundering.",
    "detection_rate": "Same as recall at the threshold, phrased for coverage.",
}


@dataclass
class EvalResult:
    has_labels: bool
    n_accounts: int = 0
    n_suspicious: int = 0
    base_rate: float = 0.0
    roc_auc: float = float("nan")
    pr_auc: float = float("nan")
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    threshold: float = 0.0
    precision: float = float("nan")
    recall: float = float("nan")
    f1: float = float("nan")
    fpr: float = float("nan")
    fnr: float = float("nan")
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0
    misclassified: pd.DataFrame = field(default_factory=pd.DataFrame)


def account_ground_truth(edges: pd.DataFrame, index) -> pd.Series:
    """Boolean Series over `index`: True if the account touches any laundering
    transaction. Returns all-False if the file has no positive labels."""
    truth = pd.Series(False, index=index)
    if "is_laundering" not in edges.columns:
        return truth
    le = edges[edges["is_laundering"] == 1]
    suspicious = set(le["from_node"]) | set(le["to_node"])
    truth.loc[truth.index.isin(suspicious)] = True
    return truth


def evaluate(scored: pd.DataFrame, edges: pd.DataFrame,
             threshold: float | None = None,
             ks: tuple | None = None) -> EvalResult:
    """Compare the risk ranking against ground truth. Safe when labels are
    absent or degenerate (all one class)."""
    threshold = CONFIG.risk_threshold if threshold is None else threshold
    ks = CONFIG.precision_at_k if ks is None else ks

    y_true = account_ground_truth(edges, scored.index).astype(int)
    y_score = scored["risk_score"].astype(float)
    n_pos = int(y_true.sum())

    res = EvalResult(
        has_labels=n_pos > 0,
        n_accounts=len(scored),
        n_suspicious=n_pos,
        base_rate=n_pos / max(len(scored), 1),
        threshold=threshold,
    )
    if n_pos == 0:
        logger.warning("No laundering-labelled accounts in this slice; "
                       "ranking metrics cannot be computed.")
        return res

    # ---- ranking metrics (threshold-free) --------------------------------
    order = list(scored.sort_values("risk_score", ascending=False).index)
    truth_set = set(y_true[y_true == 1].index)
    for k in ks:
        topk = order[:k]
        res.precision_at_k[k] = len(set(topk) & truth_set) / max(len(topk), 1)

    if 0 < n_pos < len(scored):  # need both classes present
        res.roc_auc = float(roc_auc_score(y_true, y_score))
        res.pr_auc = float(average_precision_score(y_true, y_score))

    # ---- threshold metrics + confusion matrix ----------------------------
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res.tp, res.fp, res.tn, res.fn = int(tp), int(fp), int(tn), int(fn)
    res.precision = tp / (tp + fp) if (tp + fp) else 0.0
    res.recall = tp / (tp + fn) if (tp + fn) else 0.0
    res.f1 = (2 * res.precision * res.recall /
              (res.precision + res.recall)) if (res.precision + res.recall) else 0.0
    res.fpr = fp / (fp + tn) if (fp + tn) else 0.0
    res.fnr = fn / (fn + tp) if (fn + tp) else 0.0

    # ---- surface the wrong calls for investigation (req. #6) -------------
    wrong = scored.copy()
    wrong["is_laundering_truth"] = y_true
    wrong["predicted_suspicious"] = y_pred.values
    fp_rows = wrong[(wrong["predicted_suspicious"] == 1) &
                    (wrong["is_laundering_truth"] == 0)].copy()
    fn_rows = wrong[(wrong["predicted_suspicious"] == 0) &
                    (wrong["is_laundering_truth"] == 1)].copy()
    fp_rows["error_type"] = "False Positive"
    fn_rows["error_type"] = "False Negative"
    res.misclassified = pd.concat([fp_rows, fn_rows])[
        ["risk_score", "community", "error_type"]
    ].sort_values("risk_score", ascending=False)

    return res


def summarise(res: EvalResult) -> str:
    if not res.has_labels:
        return ("No laundering labels present in this data slice — evaluation "
                "unavailable. Use a slice that contains Is Laundering == 1 rows.")
    lines = [
        f"Accounts: {res.n_accounts:,} | laundering: {res.n_suspicious:,} "
        f"(base rate {res.base_rate:.3%})",
        f"ROC-AUC: {res.roc_auc:.3f} | PR-AUC: {res.pr_auc:.3f}",
        "Precision@k: " + ", ".join(
            f"@{k}={v:.1%}" for k, v in res.precision_at_k.items()),
        f"@threshold {res.threshold:.0f}:  precision={res.precision:.1%}  "
        f"recall={res.recall:.1%}  F1={res.f1:.2f}",
        f"Confusion  TP={res.tp} FP={res.fp} TN={res.tn} FN={res.fn}  "
        f"| FPR={res.fpr:.1%} FNR={res.fnr:.1%}",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    from pipeline import run
    r = run("sample_trans.csv")
    print(summarise(evaluate(r["scored"], r["edges"])))