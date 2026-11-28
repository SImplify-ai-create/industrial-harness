from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .drift import classify_model_performance


@dataclass
class GateResult:
    passed: bool
    reason: str
    candidate_f1: float
    champion_f1: float
    gain: float
    ci_low: float
    ci_high: float
    guard_gain: float
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "reason": self.reason,
            "candidate_f1": round(self.candidate_f1, 5),
            "champion_f1": round(self.champion_f1, 5),
            "gain": round(self.gain, 5),
            "ci": [round(self.ci_low, 5), round(self.ci_high, 5)],
            "guard_gain": round(self.guard_gain, 5),
        }


def _load_model_dir(model_dir: Path) -> tuple[Any, list[str], float]:
    model = joblib.load(Path(model_dir) / "model.joblib")
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    meta = json.loads((Path(model_dir) / "metrics.json").read_text(encoding="utf-8"))
    raw_t = cfg.get("spec", {}).get("threshold", "auto")
    threshold = float(raw_t) if isinstance(raw_t, (int, float)) else float(meta.get("threshold", 0.5))
    return model, cfg.get("features", []), threshold


def _proba(model, df: pd.DataFrame, features: list[str]) -> np.ndarray:
    cols = [c for c in features if c in df.columns]
    if not cols:
        raise ValueError("评测数据缺少模型特征")
    return model.predict_proba(df[cols].astype(float).values)[:, 1]


def _bootstrap_diff(cand_ok: np.ndarray, champ_ok: np.ndarray, n: int, alpha: float, seed: int) -> tuple[float, float, float]:
    diff = cand_ok.astype(float) - champ_ok.astype(float)
    mean = float(diff.mean()) if len(diff) else 0.0
    if len(diff) == 0:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    samples = np.array([diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)])
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def _eval(model, feats, threshold, df, cfg):
    y = (df[cfg.target].values == cfg.positive_label).astype(int)
    proba = _proba(model, df, feats)
    metrics = classify_model_performance(y, proba, threshold, cfg.positive_label)
    return metrics, (proba >= threshold).astype(int) == y


def evaluate_dir(model_dir: Path, df: pd.DataFrame, cfg) -> dict[str, Any]:
    """在指定数据切片上评估一个已落盘模型，用于候选排名与上线前复核。"""
    model, feats, threshold = _load_model_dir(model_dir)
    metrics, _ = _eval(model, feats, threshold, df, cfg)
    return metrics


def evaluate_gate(
    candidate_dir: Path,
    champion_dir: Path | None,
    primary_df: pd.DataFrame,
    guard_df: pd.DataFrame,
    cfg,
    seed: int = 7,
) -> GateResult:
    """上线闸门。

    主判据 = 最近有标签流上的配对增益（bootstrap CI）；
    护栏 = 参考分布上不允许灾难性回退（防遗忘）。两者都过才上线。
    """
    cand_model, cand_feats, cand_t = _load_model_dir(candidate_dir)
    cand_metrics, cand_ok = _eval(cand_model, cand_feats, cand_t, primary_df, cfg)
    cand_f1 = float(cand_metrics["f1"])
    cand_guard_metrics, _ = _eval(cand_model, cand_feats, cand_t, guard_df, cfg)

    if champion_dir is None:
        return GateResult(
            passed=True,
            reason="首个可用版本，直接建立 champion",
            candidate_f1=cand_f1,
            champion_f1=0.0,
            gain=cand_f1,
            ci_low=cand_f1,
            ci_high=cand_f1,
            guard_gain=float(cand_guard_metrics["f1"]),
            metrics=cand_metrics,
        )

    champ_model, champ_feats, champ_t = _load_model_dir(champion_dir)
    champ_metrics, champ_ok = _eval(champ_model, champ_feats, champ_t, primary_df, cfg)
    champ_guard_metrics, _ = _eval(champ_model, champ_feats, champ_t, guard_df, cfg)
    champ_f1 = float(champ_metrics["f1"])

    gain = cand_f1 - champ_f1
    guard_gain = float(cand_guard_metrics["f1"]) - float(champ_guard_metrics["f1"])
    _, ci_low, ci_high = _bootstrap_diff(cand_ok, champ_ok, cfg.gate.bootstrap_n, cfg.gate.alpha, seed)

    passed = (
        gain >= cfg.gate.min_gain
        and ci_low >= -cfg.gate.max_regression
        and guard_gain >= -cfg.gate.guard_max_drop
    )
    if passed:
        reason = f"近端增益 {gain:+.4f}，CI 下界 {ci_low:+.4f}，参考集护栏 {guard_gain:+.4f}"
    elif gain < cfg.gate.min_gain:
        reason = f"近端增益 {gain:+.4f} 低于闸门 {cfg.gate.min_gain}"
    elif guard_gain < -cfg.gate.guard_max_drop:
        reason = f"参考分布回退 {guard_gain:+.4f}，超过护栏 {cfg.gate.guard_max_drop}"
    else:
        reason = f"配对增益不显著（CI 下界 {ci_low:+.4f}）"
    return GateResult(
        passed=passed,
        reason=reason,
        candidate_f1=cand_f1,
        champion_f1=champ_f1,
        gain=gain,
        ci_low=ci_low,
        ci_high=ci_high,
        guard_gain=guard_gain,
        metrics=cand_metrics,
    )
