from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config, DriftConfig


@dataclass
class DriftReport:
    severity: str  # none | warning | critical
    score: float
    features: dict[str, dict[str, float]] = field(default_factory=dict)
    label_rate_shift: float = 0.0
    ks_hits: list[str] = field(default_factory=list)
    n_current: int = 0
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "score": round(self.score, 4),
            "label_rate_shift": round(self.label_rate_shift, 4),
            "ks_hits": list(self.ks_hits),
            "n_current": self.n_current,
            "features": {k: {kk: round(vv, 4) for kk, vv in v.items()} for k, v in self.features.items()},
            "notes": list(self.notes),
        }


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI：分箱后比较分布。类别型（唯一值少）走取值占比。"""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[np.isfinite(e)]
    a = a[np.isfinite(a)]
    if e.size == 0 or a.size == 0:
        return 0.0

    uniq = np.unique(e)
    if uniq.size <= 10:
        ep = pd.Series(e).value_counts(normalize=True)
        ap = pd.Series(a).value_counts(normalize=True)
        idx = sorted(set(ep.index) | set(ap.index))
        ev = np.clip(np.array([ep.get(i, 0.0) for i in idx]), 1e-6, None)
        av = np.clip(np.array([ap.get(i, 0.0) for i in idx]), 1e-6, None)
    else:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        if edges.size < 3:
            return 0.0
        eh, _ = np.histogram(e, edges)
        ah, _ = np.histogram(a, edges)
        ev = np.clip(eh / max(eh.sum(), 1), 1e-6, None)
        av = np.clip(ah / max(ah.sum(), 1), 1e-6, None)
    return float(np.sum((av - ev) * np.log(av / ev)))


def detect_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    cfg: Config,
    has_labels: bool = True,
) -> DriftReport:
    dc: DriftConfig = cfg.drift
    report = DriftReport(severity="none", score=0.0, n_current=len(current))
    if current.empty or len(current) < 30:
        report.notes.append("当前批次样本过少，跳过漂移判定")
        return report

    max_psi = 0.0
    for col in features:
        if col not in current.columns or col not in reference.columns:
            report.notes.append(f"缺少特征列 {col}")
            continue
        psi = population_stability_index(reference[col].values, current[col].values)
        ks_p = 1.0
        try:
            ks_p = float(stats.ks_2samp(reference[col].values, current[col].values, method="asymp").pvalue)
        except Exception:
            pass
        report.features[col] = {"psi": psi, "ks_pvalue": ks_p}
        max_psi = max(max_psi, psi)
        if ks_p < dc.ks_alpha:
            report.ks_hits.append(col)

    report.score = max_psi
    if has_labels and cfg.target in current.columns:
        ref_rate = float((reference[cfg.target] == cfg.positive_label).mean())
        cur_rate = float((current[cfg.target] == cfg.positive_label).mean())
        report.label_rate_shift = abs(cur_rate - ref_rate)

    if max_psi >= dc.psi_crit or report.label_rate_shift >= dc.label_rate_crit:
        report.severity = "critical"
    elif max_psi >= dc.psi_warn or report.label_rate_shift >= dc.label_rate_warn or len(report.ks_hits) >= 3:
        report.severity = "warning"
    return report


def classify_model_performance(
    y_true: np.ndarray, proba: np.ndarray, threshold: float, positive_label: int = 1
) -> dict[str, float]:
    from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

    pred = (proba >= threshold).astype(int)
    y = (np.asarray(y_true) == positive_label).astype(int)
    out = {
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "positive_rate": float(pred.mean()),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y, proba))
    except ValueError:
        out["roc_auc"] = 0.5
    return out
