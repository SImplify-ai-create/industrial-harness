"""内部基准：按 MLE-bench 的 prepare/grade 契约做赛前自测。

为什么不用 openai/mle-bench 原样跑：它按 Kaggle competition 组织、要联网拉数据和
评测容器，离线只读镜像里跑不动。这里把它的**接口语义**（submission.csv + answers.csv
→ 一个可复现分数）落到我们自己的两个任务上，用来在赛前量化 Harness 的能力：

    synthetic-drift : 两阶段漂移的工业表格二分类（与闭环同分布，能直接反映策略层好坏）
    cmapss-rul      : NASA C-MAPSS FD001 剩余寿命回归（真实工业时序，检验特征/模型层）

用法：
    python -m harness.integrations.bench --task synthetic-drift --work state/bench
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCH_DATA = PROJECT_ROOT / "data"


# ------------------------------------------------------------------ 任务定义

@dataclass
class BenchTask:
    name: str
    kind: str  # classification | regression
    description: str
    prepare: Callable[[Path], dict[str, Path]]
    grade: Callable[[Path, Path], dict[str, float]]


# ------------------------------------------------------- synthetic-drift 任务

def _prep_synthetic(work: Path) -> dict[str, Path]:
    from ..data import make_synthetic_dataset

    raw = work / "raw"
    make_synthetic_dataset(raw, n=6000, shards=6, seed=7)
    ref = pd.read_csv(raw / "reference.csv")
    s1 = pd.read_csv(raw / "stream_01.csv")
    s4 = pd.read_csv(raw / "stream_04.csv")
    train = pd.concat([ref, s1], ignore_index=True)
    val = s4.copy()
    answers = val[["sample_id", "label"]].rename(columns={"label": "answer"})
    (work / "train.csv").parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(work / "train.csv", index=False)
    val.drop(columns=["label"]).to_csv(work / "val.csv", index=False)
    answers.to_csv(work / "answers.csv", index=False)
    return {"train": work / "train.csv", "val": work / "val.csv", "answers": work / "answers.csv"}


def _grade_classification(submission: Path, answers: Path) -> dict[str, float]:
    sub = pd.read_csv(submission)
    ans = pd.read_csv(answers)
    merged = sub.merge(ans, on="sample_id", how="inner")
    if merged.empty:
        raise ValueError("submission 与 answers 没有交集")
    y = merged["answer"].to_numpy()
    score_col = "proba" if "proba" in merged.columns else "prediction"
    pred = merged[score_col].to_numpy(dtype=float)
    out = {"n": float(len(merged))}
    if score_col == "proba":
        out["roc_auc"] = float(roc_auc_score(y, pred)) if len(set(y)) > 1 else 0.5
        out["accuracy"] = float(((pred >= 0.5).astype(int) == y).mean())
    else:
        out["accuracy"] = float((pred.astype(int) == y).mean())
    return out


# ----------------------------------------------------------- cmapss-rul 任务

def _cmapss_frame(path: Path) -> pd.DataFrame:
    cols = ["unit", "cycle"] + [f"op{i}" for i in range(1, 4)] + [f"s{i}" for i in range(1, 22)]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cols, engine="python")
    return df.dropna(axis=1, how="all")


def _cmapss_features(df: pd.DataFrame, window: int = 5) -> pd.DataFrame:
    sensor_cols = [c for c in df.columns if c.startswith("s")]
    rows = []
    for unit, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        tail = g.tail(window)
        feat: dict[str, Any] = {"unit": int(unit)}
        for c in sensor_cols:
            feat[f"{c}_mean"] = float(tail[c].mean())
            feat[f"{c}_std"] = float(tail[c].std(ddof=0))
        feat["cycle_last"] = float(tail["cycle"].iloc[-1])
        feat["cycle_span"] = float(tail["cycle"].iloc[-1] - tail["cycle"].iloc[0] + 1)
        rows.append(feat)
    return pd.DataFrame(rows)


def _cmapss_dir() -> Path:
    for cand in (PROJECT_ROOT / "cmapss", PROJECT_ROOT.parent / "cmapss"):
        if (cand / "train_FD001.txt").exists():
            return cand
    raise FileNotFoundError(
        "未找到 cmapss/train_FD001.txt（已查 %s）" % ", ".join(str(PROJECT_ROOT / "cmapss"))
    )


def _prep_cmapss(work: Path) -> dict[str, Path]:
    raw_dir = _cmapss_dir()
    train_raw = raw_dir / "train_FD001.txt"
    test_raw = raw_dir / "test_FD001.txt"
    rul_raw = raw_dir / "RUL_FD001.txt"
    if not (train_raw.exists() and test_raw.exists() and rul_raw.exists()):
        raise FileNotFoundError(f"{raw_dir} 缺少 train/test/RUL_FD001.txt")
    train_df = _cmapss_frame(train_raw)
    test_df = _cmapss_frame(test_raw)
    truth = pd.read_csv(rul_raw, header=None, names=["rul"])["rul"].to_numpy()

    # 训练：每个发动机取最后 10 个循环的滑窗特征，RUL 截断到 130
    rows = []
    for unit, g in train_df.groupby("unit"):
        g = g.sort_values("cycle")
        last = g["cycle"].max()
        for cutoff in range(max(1, last - 9), last + 1):
            part = g[g["cycle"] <= cutoff]
            feat = _cmapss_features(part).iloc[0].to_dict()
            feat["rul"] = float(min(130, last - cutoff))
            rows.append(feat)
    train_feat = pd.DataFrame(rows)

    test_feat = _cmapss_features(test_df)
    answers = pd.DataFrame({"unit": test_feat["unit"].astype(int), "answer": truth[: len(test_feat)]})
    work.mkdir(parents=True, exist_ok=True)
    train_feat.to_csv(work / "train.csv", index=False)
    test_feat.to_csv(work / "val.csv", index=False)
    answers.to_csv(work / "answers.csv", index=False)
    return {"train": work / "train.csv", "val": work / "val.csv", "answers": work / "answers.csv"}


def _grade_regression(submission: Path, answers: Path) -> dict[str, float]:
    sub = pd.read_csv(submission)
    ans = pd.read_csv(answers)
    merged = sub.merge(ans, on="unit", how="inner")
    if merged.empty:
        raise ValueError("submission 与 answers 没有交集")
    pred = merged["prediction"].to_numpy(dtype=float)
    truth = merged["answer"].to_numpy(dtype=float)
    return {"n": float(len(merged)), "rmse": float(np.sqrt(mean_squared_error(truth, pred)))}


TASKS: dict[str, BenchTask] = {
    "synthetic-drift": BenchTask(
        name="synthetic-drift", kind="classification",
        description="参考分布 + 协变量漂移分片训练，概念漂移分片验证（AUC/ACC）",
        prepare=_prep_synthetic, grade=_grade_classification,
    ),
    "cmapss-rul": BenchTask(
        name="cmapss-rul", kind="regression",
        description="NASA C-MAPSS FD001 剩余寿命回归（RMSE，越低越好）",
        prepare=_prep_cmapss, grade=_grade_regression,
    ),
}


# ------------------------------------------------------------------- 运行器

def run_task(name: str, work: str | Path, seed: int = 7) -> dict[str, Any]:
    task = TASKS[name]
    work = Path(work) / name
    files = task.prepare(work)
    train = pd.read_csv(files["train"])
    val = pd.read_csv(files["val"])

    if task.kind == "classification":
        feats = [c for c in train.columns if c not in ("sample_id", "label", "batch")]
        model = HistGradientBoostingClassifier(max_iter=120, random_state=seed)
        model.fit(train[feats], train["label"])
        proba = model.predict_proba(val[feats])[:, 1]
        pd.DataFrame({"sample_id": val["sample_id"], "proba": proba, "prediction": (proba >= 0.5).astype(int)}).to_csv(
            work / "submission.csv", index=False
        )
    else:
        feats = [c for c in train.columns if c not in ("unit", "rul")]
        model = Ridge(alpha=1.0)
        model.fit(train[feats], np.log1p(train["rul"].to_numpy()))
        pred = np.clip(np.expm1(model.predict(val[feats])), 0, 130)
        pd.DataFrame({"unit": val["unit"].astype(int), "prediction": pred}).to_csv(work / "submission.csv", index=False)

    metrics = task.grade(work / "submission.csv", files["answers"])
    return {"task": name, "kind": task.kind, "metrics": metrics, "work": str(work)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Harness 内部基准（MLE-bench 契约）")
    ap.add_argument("--task", default="synthetic-drift", choices=sorted(TASKS))
    ap.add_argument("--work", default=str(PROJECT_ROOT / "state" / "bench"))
    args = ap.parse_args(argv)
    result = run_task(args.task, args.work)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
