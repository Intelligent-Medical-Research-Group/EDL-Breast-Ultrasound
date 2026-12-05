"""Binary diagnostic performance metrics, stratified bootstrap CIs, and paired tests."""

from __future__ import annotations

from math import comb
from typing import Any

import numpy as np
from scipy.stats import chi2, norm
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score


def classification_metrics(
    y_true: np.ndarray,
    pos_scores: np.ndarray,
    cutoff: float = 0.5,
) -> dict[str, Any]:
    """Compute binary diagnostic metrics with malignancy (1) as the positive class."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(pos_scores, dtype=float)
    if len(y) == 0:
        return {
            "accuracy": float("nan"),
            "f1": float("nan"),
            "auc": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "tp": 0,
        }
    pred = (scores >= cutoff).astype(int)
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    auc = float(roc_auc_score(y, scores)) if np.unique(y).size == 2 else float("nan")
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan")
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "auc": auc,
        "sensitivity": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "specificity": spec,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    pos_scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
    cutoff: float = 0.5,
) -> dict[str, dict[str, float]]:
    """Compute image-level stratified percentile 95% confidence intervals."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(pos_scores, dtype=float)
    if n_boot <= 0 or len(y) == 0:
        return {}
    rng = np.random.default_rng(seed)
    class_idx = [np.flatnonzero(y == c) for c in (0, 1)]
    keys = ("accuracy", "f1", "auc", "sensitivity", "specificity")
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        boot_idx = np.concatenate([rng.choice(idx, len(idx), replace=True) for idx in class_idx if len(idx) > 0])
        m = classification_metrics(y[boot_idx], scores[boot_idx], cutoff=cutoff)
        for k in keys:
            samples[k].append(m[k])
    return {
        k: {
            "low": float(np.nanpercentile(samples[k], 2.5)),
            "high": float(np.nanpercentile(samples[k], 97.5)),
        }
        for k in keys
    }


def evaluate_selective_predictions(
    y_true: np.ndarray,
    pos_scores: np.ndarray,
    uncertainty: np.ndarray,
    tau: float,
    n_boot: int = 2000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Evaluate full-set, accepted-subset (u < tau), and rejected-subset (u >= tau) performance."""
    y = np.asarray(y_true, dtype=int)
    scores = np.asarray(pos_scores, dtype=float)
    u = np.asarray(uncertainty, dtype=float)

    accept_mask = u < tau
    reject_mask = ~accept_mask
    n_total = int(len(y))
    n_acc = int(accept_mask.sum())
    n_rej = int(reject_mask.sum())

    base_metrics = classification_metrics(y, scores)
    acc_metrics = classification_metrics(y[accept_mask], scores[accept_mask])

    preds = (scores >= 0.5).astype(int)
    err_rej = float((preds[reject_mask] != y[reject_mask]).mean()) if n_rej > 0 else float("nan")
    err_acc = float((preds[accept_mask] != y[accept_mask]).mean()) if n_acc > 0 else float("nan")

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_accepted": n_acc,
        "n_rejected": n_rej,
        "coverage": n_acc / n_total if n_total else 0.0,
        "rejection_rate": n_rej / n_total if n_total else 0.0,
        "tau": float(tau),
        "full_set": base_metrics,
        "accepted_subset": acc_metrics,
        "delta_f1": float(acc_metrics["f1"] - base_metrics["f1"]),
        "error_rate_rejected": err_rej,
        "error_rate_accepted": err_acc,
    }
    if n_boot > 0:
        out["full_set_ci95"] = stratified_bootstrap_ci(y, scores, n_boot=n_boot, seed=seed)
        if n_acc > 0:
            out["accepted_subset_ci95"] = stratified_bootstrap_ci(
                y[accept_mask], scores[accept_mask], n_boot=n_boot, seed=seed + 1000
            )
    return out


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranked = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j < len(x) and x[order[j]] == x[order[i]]:
            j += 1
        ranked[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranked


def delong_pvalue(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray) -> float:
    """Two-sided paired DeLong test for correlated ROC AUCs."""
    y = np.asarray(y_true, dtype=int)
    scores = np.vstack([np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)])
    order = np.argsort(-y, kind="mergesort")
    scores = scores[:, order]
    m = int(y.sum())
    n = scores.shape[1] - m
    if m == 0 or n == 0:
        return float("nan")
    pos = scores[:, :m]
    neg = scores[:, m:]
    tx = np.vstack([_midrank(pos[r]) for r in range(2)])
    ty = np.vstack([_midrank(neg[r]) for r in range(2)])
    tz = np.vstack([_midrank(scores[r]) for r in range(2)])
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01, ddof=1) if m > 1 else np.zeros((2, 2))
    sy = np.cov(v10, ddof=1) if n > 1 else np.zeros((2, 2))
    cov = sx / m + sy / n
    aucs = (tz[:, :m].sum(axis=1) - m * (m + 1) / 2.0) / (m * n)
    diff = float(aucs[1] - aucs[0])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if not np.isfinite(var) or var <= 0:
        return 1.0 if abs(diff) < 1e-12 else 0.0
    return float(2.0 * norm.sf(abs(diff / np.sqrt(var))))


def mcnemar_pvalue(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> float:
    """Two-sided paired McNemar test for classification correctness."""
    y = np.asarray(y_true, dtype=int)
    corr_a = np.asarray(pred_a, dtype=int) == y
    corr_b = np.asarray(pred_b, dtype=int) == y
    b = int((corr_a & ~corr_b).sum())
    c = int((~corr_a & corr_b).sum())
    n = b + c
    if n == 0:
        return 1.0
    if n <= 25:
        k = min(b, c)
        cdf = sum(comb(n, i) for i in range(k + 1))
        return float(min(1.0, 2.0 * cdf / (2**n)))
    return float(chi2.sf((abs(b - c) - 1.0) ** 2 / n, 1))
