"""漂移三件套：Evidently（报告）/ NannyML（无标签性能估计）/ alibi-detect（统计检验）。

每个后端都是"装了就用真库、没装就明确降级"的两态，绝不静默假装成功：
返回结构里带 `backend` 与 `status`，调用方可以据此在实验记录里写清楚
"这次漂移判断是不是真由第三方库给出的"。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ------------------------------------------------------------------ Evidently

def _walk_find(obj: Any, *needles: str) -> Any:
    """在嵌套 dict/list 里找第一个 key 同时包含全部 needle 的值。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = str(k).lower()
            if all(n in key for n in needles):
                return v
        for v in obj.values():
            found = _walk_find(v, *needles)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _walk_find(v, *needles)
            if found is not None:
                return found
    return None


def evidently_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """跑 Evidently DataDriftPreset，落 HTML + 结构化摘要。"""
    cols = [c for c in features if c in reference.columns and c in current.columns]
    if not cols:
        return {"backend": "evidently", "status": "no-features", "drift_share": None}
    ref, cur = reference[cols], current[cols]
    try:
        try:  # Evidently >= 0.7
            from evidently import Report  # type: ignore
            from evidently.presets import DataDriftPreset  # type: ignore

            report = Report([DataDriftPreset()])
            result = report.run(reference_data=ref, current_data=cur)
            as_dict = result.dict()
        except Exception:  # Evidently 0.4 ~ 0.6
            from evidently.report import Report  # type: ignore
            from evidently.metric_preset import DataDriftPreset  # type: ignore

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref, current_data=cur)
            result = report
            as_dict = report.as_dict()
        html_path = None
        if out_dir is not None:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            html_path = out / "evidently_drift.html"
            result.save_html(str(html_path))
        share = _walk_find(as_dict, "drift", "share")
        drifted = _walk_find(as_dict, "number", "drifted")
        return {
            "backend": "evidently",
            "status": "ok",
            "drift_share": float(share) if isinstance(share, (int, float)) else None,
            "drifted_columns": int(drifted) if isinstance(drifted, (int, float)) else None,
            "report_html": str(html_path) if html_path else None,
            "per_column": _per_column(as_dict),
        }
    except Exception as exc:  # 未安装 / API 不兼容
        return {"backend": "evidently", "status": f"unavailable: {type(exc).__name__}: {exc}"}


def _per_column(as_dict: Any) -> dict[str, float]:
    """从报告里抽每列漂移分数（不同版本键名不同，抽不到就返回空）。"""
    out: dict[str, float] = {}
    data = as_dict.get("metrics", as_dict) if isinstance(as_dict, dict) else as_dict
    if not isinstance(data, list):
        return out
    for item in data:
        if not isinstance(item, dict):
            continue
        result = item.get("result") or item.get("value") or {}
        if not isinstance(result, dict):
            continue
        col = result.get("column_name") or result.get("column")
        score = result.get("drift_score")
        if col and isinstance(score, (int, float)):
            out[str(col)] = float(score)
    return out


# ------------------------------------------------------------------- NannyML

def nannyml_cbpe(
    reference: pd.DataFrame,
    analysis: pd.DataFrame,
    chunk_size: int = 200,
) -> dict[str, Any]:
    """CBPE：用参考集上的真实标签 + 预测概率，估计分析集（无标签）的性能。

    期望列：y_true / y_pred_proba / y_pred（与我们的 evaluate_dir 输出对齐）。
    """
    need = {"y_true", "y_pred_proba", "y_pred"}
    if not need.issubset(reference.columns) or not need.issubset(analysis.columns):
        return {"backend": "nannyml", "status": f"missing-columns: {sorted(need)}"}
    try:
        import nannyml as nml  # type: ignore

        calc = nml.CBPE(
            y_pred_proba="y_pred_proba",
            y_pred="y_pred",
            y_true="y_true",
            metrics=["roc_auc", "f1"],
            chunk_size=max(50, int(chunk_size)),
            problem_type="classification_binary",
        )
        calc.fit(reference[list(need)])
        result = calc.estimate(analysis[list(need)])
        frame = getattr(result, "data", None)
        if frame is None or frame.empty:
            return {"backend": "nannyml", "status": "empty-result"}

        def _col(name: str):
            if isinstance(frame.columns, pd.MultiIndex):
                if (name, "value") in frame.columns:
                    return frame[(name, "value")]
                return None
            return frame[name] if name in frame.columns else None

        estimated: dict[str, float] = {}
        for metric in ("roc_auc", "f1"):
            series = _col(metric)
            if series is None:
                continue
            values = series.dropna()
            if not values.empty:
                estimated[metric] = float(values.iloc[-1])
        if isinstance(frame.columns, pd.MultiIndex) and ("chunk", "chunk_index") in frame.columns:
            chunks = int(frame[("chunk", "chunk_index")].nunique())
        else:
            chunks = int(frame["chunk_index"].nunique()) if "chunk_index" in frame.columns else None
        return {"backend": "nannyml", "status": "ok", "estimated": estimated, "chunks": chunks}
    except Exception as exc:
        return {"backend": "nannyml", "status": f"unavailable: {type(exc).__name__}: {exc}"}


# --------------------------------------------------------------- alibi-detect

def mmd_rbf_numpy(x_ref: np.ndarray, x_cur: np.ndarray, n_perm: int = 200, seed: int = 7) -> dict[str, float]:
    """纯 NumPy 的 MMD² + 置换检验 —— alibi-detect 无可用后端时的等价检验。"""
    def _mmd2(a: np.ndarray, b: np.ndarray, gamma: float) -> float:
        def k(x: np.ndarray, y: np.ndarray) -> np.ndarray:
            d2 = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1)
            return np.exp(-gamma * d2)

        n, m = len(a), len(b)
        kaa, kbb, kab = k(a, a), k(b, b), k(a, b)
        return float((kaa.sum() - np.trace(kaa)) / (n * (n - 1)) + (kbb.sum() - np.trace(kbb)) / (m * (m - 1)) - 2 * kab.mean())

    rng = np.random.default_rng(seed)
    pooled = np.vstack([x_ref, x_cur])
    scale = float(np.median(np.var(pooled, axis=0)) + 1e-9)
    gamma = 1.0 / (2 * scale)
    observed = _mmd2(x_ref, x_cur, gamma)
    count = 0
    n = len(x_ref)
    for _ in range(n_perm):
        idx = rng.permutation(len(pooled))
        stat = _mmd2(pooled[idx[:n]], pooled[idx[n:]], gamma)
        if stat >= observed:
            count += 1
    return {"mmd2": observed, "p_value": (count + 1) / (n_perm + 1)}


def alibi_mmd(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    p_val: float = 0.05,
) -> dict[str, Any]:
    """alibi-detect MMDDrift；后端不可用时退到等价 NumPy 检验并标注。"""
    cols = [c for c in features if c in reference.columns and c in current.columns]
    if not cols:
        return {"backend": "alibi-detect", "status": "no-features"}
    x_ref = reference[cols].to_numpy(dtype=np.float32)
    x_cur = current[cols].to_numpy(dtype=np.float32)
    try:
        import importlib.util as _ilu

        # alibi-detect 的 cvm_online 在 import 期就依赖 numba；numba 无法加载时直接走等价实现
        if _ilu.find_spec("numba") is None:
            raise ModuleNotFoundError("numba 不可用（alibi-detect 的包级导入依赖它）")

        from alibi_detect.cd import MMDDrift  # type: ignore

        errors = []
        for backend in ("pytorch", "tensorflow"):
            try:
                detector = MMDDrift(x_ref, backend=backend, p_val=p_val)
                preds = detector.predict(x_cur)
                data = preds.get("data", {})
                return {
                    "backend": f"alibi-detect[{backend}]",
                    "status": "ok",
                    "is_drift": bool(preds.get("data", {}).get("is_drift", 0)),
                    "p_value": float(data.get("p_val", float("nan"))),
                    "threshold": float(data.get("threshold", float("nan"))),
                }
            except Exception as exc:  # 该后端缺依赖
                errors.append(f"{backend}: {type(exc).__name__}")
        raise RuntimeError(", ".join(errors))
    except Exception as exc:
        fallback = mmd_rbf_numpy(x_ref, x_cur)
        return {
            "backend": "alibi-detect",
            "status": f"fallback-numpy ({type(exc).__name__})",
            "is_drift": bool(fallback["p_value"] < p_val),
            "p_value": fallback["p_value"],
            "mmd2": fallback["mmd2"],
        }


# ------------------------------------------------------------------ 联合判定

def cross_check_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    out_dir: str | Path | None = None,
    p_val: float = 0.05,
) -> dict[str, Any]:
    """三路交叉：Evidently 报告 + alibi 统计检验 + （有概率列时）NannyML 无标签估计。

    返回 agreement：≥2 路判漂移才算漂移，单路报警只降级为 warning —— 这是我们
    config.drift.mmd_z_threshold + ks 双路联合判据在库层面的对应物。
    """
    results: dict[str, Any] = {
        "evidently": evidently_drift(reference, current, features, out_dir),
        "alibi": alibi_mmd(reference, current, features, p_val),
    }
    if {"y_true", "y_pred_proba", "y_pred"}.issubset(current.columns) and {"y_true", "y_pred_proba", "y_pred"}.issubset(reference.columns):
        results["nannyml"] = nannyml_cbpe(reference, current)

    # 只有真正的"漂移检验"才投票；NannyML 是无标签性能估计，单独汇报不参与投票
    drift_tests = [r for r in results.values() if "is_drift" in r or isinstance(r.get("drift_share"), (int, float))]
    votes = [
        bool(r.get("is_drift")) if "is_drift" in r else float(r["drift_share"]) >= 0.5
        for r in drift_tests
    ]
    available = [r for r in drift_tests if str(r.get("status", "")).startswith(("ok", "fallback"))]
    n_true = sum(votes)
    if not available:
        level = "unavailable"
    elif len(available) < 2:
        # 只有一路可用时不能宣称"交叉确认"，最多给到 warning
        level = "warning" if n_true else "single-source-none"
    elif n_true >= 2:
        level = "critical"
    elif n_true == 1:
        level = "warning"
    else:
        level = "none"
    results["agreement"] = {"votes": votes, "n_available": len(available), "level": level}
    return results
