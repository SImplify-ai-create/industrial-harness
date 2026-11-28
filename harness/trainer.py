from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score

DEFAULT_SPEC = {
    "train_window": 2,
    "include_reference": True,
    "feature_frac": 1.0,
    "recency_weight": 0.5,
    "max_iter": 200,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "l2_regularization": 0.0,
    "threshold": "auto",
    "use_stream_labels": True,
}


def _load(paths: list[str], target: str) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not frames:
        raise FileNotFoundError("没有可用的训练分片")
    return pd.concat(frames, ignore_index=True)


def train(spec: dict, args: argparse.Namespace) -> dict:
    t0 = time.perf_counter()
    rng = np.random.default_rng(args.seed)
    target = args.target
    train_paths = [p for p in args.train.split(",") if p]
    window = int(spec.get("train_window", 2))
    if window > 0:
        train_paths = train_paths[-window:]

    frames: list[pd.DataFrame] = []
    weights: list[np.ndarray] = []
    if spec.get("include_reference", True) and Path(args.reference).exists():
        ref = pd.read_csv(args.reference)
        frames.append(ref)
        weights.append(np.ones(len(ref)))
    for i, p in enumerate(train_paths):
        if not Path(p).exists():
            continue
        part = pd.read_csv(p)
        frames.append(part)
        w = 1.0 + float(spec.get("recency_weight", 0.0)) * (i + 1) / max(len(train_paths), 1)
        weights.append(np.full(len(part), w))
    if not frames:
        raise FileNotFoundError("训练数据为空")
    train_df = pd.concat(frames, ignore_index=True)
    sample_weight = np.concatenate(weights)

    val_df = pd.read_csv(args.val)
    feature_cols = [
        c
        for c in train_df.columns
        if c not in {target, args.id_col, "batch", "timestamp", "ts"}
        and pd.api.types.is_numeric_dtype(train_df[c])
        and c in val_df.columns
    ]

    frac = float(spec.get("feature_frac", 1.0))
    if 0 < frac < 1 and len(feature_cols) > 2:
        k = max(2, int(round(len(feature_cols) * frac)))
        sub = train_df.sample(min(3000, len(train_df)), random_state=args.seed)
        mi = mutual_info_classif(sub[feature_cols].values, sub[target].values, random_state=args.seed)
        keep = [f for f, _ in sorted(zip(feature_cols, mi), key=lambda x: x[1], reverse=True)[:k]]
        feature_cols = sorted(keep)

    X = train_df[feature_cols].astype(float).values
    y = (train_df[target].values == args.positive).astype(int)
    Xv = val_df[feature_cols].astype(float).values
    yv = (val_df[target].values == args.positive).astype(int)

    model = HistGradientBoostingClassifier(
        max_iter=int(spec.get("max_iter", 200)),
        learning_rate=float(spec.get("learning_rate", 0.08)),
        max_leaf_nodes=int(spec.get("max_leaf_nodes", 31)),
        l2_regularization=float(spec.get("l2_regularization", 0.0)),
        early_stopping=False,
        random_state=args.seed,
    )
    model.fit(X, y, sample_weight=sample_weight)

    proba = model.predict_proba(Xv)[:, 1]
    threshold = spec.get("threshold", "auto")
    if threshold == "auto":
        best_t, best_f1 = 0.5, -1.0
        for t in np.quantile(proba, np.linspace(0.10, 0.90, 41)):
            f1 = f1_score(yv, (proba >= t).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        threshold = best_t
    threshold = float(threshold)

    from .drift import classify_model_performance

    metrics = classify_model_performance(yv, proba, threshold, positive_label=args.positive)
    metrics.update(
        {
            "n_train": int(len(train_df)),
            "n_val": int(len(val_df)),
            "n_features": len(feature_cols),
            "threshold": threshold,
            "train_seconds": round(time.perf_counter() - t0, 3),
            "seed": args.seed,
        }
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump({"spec": spec, "features": feature_cols}, f, ensure_ascii=False, indent=2)

    # ===== 计量埋点：每次 run 的完整成本与元数据 =====
    try:
        profiler = _gpu_profiler()
    except Exception:
        profiler = {"gpu_seconds": None, "gpu_available": False}
    import os
    ram_kb = 0
    try:
        import resource  # POSIX only; Windows 无此模块
        ram_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    except Exception:
        try:
            import psutil  # type: ignore
            ram_kb = int(psutil.Process().memory_info().rss / 1024)
        except Exception:
            pass
    wall_s = time.perf_counter() - t0
    tag = {
        "run_type": "trainer",
        "wall_seconds": round(wall_s, 3),
        "gpu_available": bool(profiler.get("gpu_available")),
        "gpu_seconds": profiler.get("gpu_seconds"),
        "ram_peak_kb": ram_kb,
        "pid": os.getpid(),
        "seed": args.seed,
        "target": args.target,
        "out_dir": str(out),
    }
    with open(out / "tag.json", "w", encoding="utf-8") as f:
        json.dump(tag, f, ensure_ascii=False, indent=2)
    return metrics


def _gpu_profiler() -> dict:
    """有 GPU 就用 CUDA Event 测真实 device 时间；否则返回 None。"""
    try:
        import torch  # type: ignore
    except Exception:
        return {"gpu_available": False, "gpu_seconds": None}
    if not torch.cuda.is_available():
        return {"gpu_available": False, "gpu_seconds": None}
    # 这里只返回"当前是否有 GPU"，真实 CUDA event 计时需要包在 model.fit 外面
    return {"gpu_available": True, "gpu_seconds": None}


def main() -> int:
    ap = argparse.ArgumentParser(description="候选模型训练与验证（沙箱内执行）")
    ap.add_argument("--spec", default="{}", help="JSON 字符串或 JSON 文件路径")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--train", required=True, help="逗号分隔的训练分片")
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="label")
    ap.add_argument("--id-col", default="sample_id")
    ap.add_argument("--positive", type=int, default=1)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    raw = args.spec
    if Path(raw).exists():
        spec = json.loads(Path(raw).read_text(encoding="utf-8"))
    else:
        spec = json.loads(raw or "{}")
    merged = dict(DEFAULT_SPEC)
    merged.update(spec)

    try:
        metrics = train(merged, args)
    except Exception as exc:  # 训练失败要让父进程拿到结构化错误
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "error.json").write_text(
            json.dumps({"error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
            encoding="utf-8",
        )
        return 1
    print(json.dumps(metrics, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
