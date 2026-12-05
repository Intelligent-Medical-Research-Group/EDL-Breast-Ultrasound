"""Validation-calibrated uncertainty rejection threshold selection."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def select_validation_threshold(
    labels: np.ndarray,
    preds: np.ndarray,
    uncertainty: np.ndarray,
    max_rejection_rate: float = 0.15,
    k_min: float = 0.0,
    k_max: float = 3.0,
    k_step: float = 0.1,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Select tau = mean(u_valid) + k * std(u_valid) on validation data.

    Evaluates k over the discrete grid [k_min, k_max] (default 0.0 to 3.0 in steps of 0.1,
    31 candidates). Keeps candidates with validation rejection rate <= max_rejection_rate
    and selects the multiplier maximizing validation accepted-subset F1 score. Ties are
    broken by proximity of rejection rate to max_rejection_rate, then by larger k.

    Acceptance policy: accept if u < tau; reject if u >= tau.
    """
    y = np.asarray(labels, dtype=int)
    y_hat = np.asarray(preds, dtype=int)
    u = np.asarray(uncertainty, dtype=float)

    u_mean = float(u.mean())
    u_std = float(u.std(ddof=0))

    n_steps = int(round((k_max - k_min) / k_step))
    k_grid = [round(k_min + i * k_step, 4) for i in range(n_steps + 1)]

    rows: list[dict[str, Any]] = []
    for k in k_grid:
        tau = u_mean + k * u_std
        accept = u < tau
        n_acc = int(accept.sum())
        n_rej = int((~accept).sum())
        rr = n_rej / len(y) if len(y) else 0.0
        acc_f1 = float(f1_score(y[accept], y_hat[accept], zero_division=0)) if n_acc > 0 else 0.0
        rows.append(
            {
                "k": k,
                "tau": tau,
                "u_mean": u_mean,
                "u_std": u_std,
                "valid_rejection_rate": rr,
                "valid_coverage": 1.0 - rr,
                "valid_accepted_f1": acc_f1,
                "n_accepted": n_acc,
                "n_rejected": n_rej,
            }
        )

    scan = pd.DataFrame(rows)
    feasible = scan[scan["valid_rejection_rate"] <= max_rejection_rate + 1e-12].copy()
    if feasible.empty:
        chosen = scan.sort_values(["valid_rejection_rate", "k"], ascending=[True, False]).iloc[0]
    else:
        max_f1 = feasible["valid_accepted_f1"].max()
        top = feasible[feasible["valid_accepted_f1"] >= max_f1 - 1e-12].copy()
        top["dist_to_cap"] = (top["valid_rejection_rate"] - max_rejection_rate).abs()
        chosen = top.sort_values(["dist_to_cap", "k"], ascending=[True, False]).iloc[0]

    summary: dict[str, Any] = {
        "tau": float(chosen["tau"]),
        "k": float(chosen["k"]),
        "u_mean_valid": u_mean,
        "u_std_valid": u_std,
        "valid_accepted_f1": float(chosen["valid_accepted_f1"]),
        "valid_rejection_rate": float(chosen["valid_rejection_rate"]),
        "valid_coverage": float(chosen["valid_coverage"]),
        "max_rejection_rate": float(max_rejection_rate),
        "k_grid": {"min": k_min, "max": k_max, "step": k_step, "num_candidates": len(k_grid)},
        "policy": "accept if u < tau; reject if u >= tau",
    }
    return summary, scan
