from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

FEATURES = [f"f{i}" for i in range(12)]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def make_synthetic_dataset(
    out_dir: Path,
    n: int = 6000,
    shards: int = 6,
    seed: int = 7,
) -> dict:
    """生成带两阶段漂移的工业表格数据，用于本地闭环自测。

    batch 0        : 参考分布
    batch >= 2     : 协变量漂移（传感器均值/方差变化）
    batch >= 4     : 概念漂移（特征与缺陷的因果关系反转）
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    X = rng.normal(size=(n, len(FEATURES)))
    X[:, 8] = rng.integers(0, 5, n)
    X[:, 9] = rng.integers(0, 3, n)
    batch = np.minimum((np.arange(n) * shards // n).astype(int), shards - 1)

    base = 2.2 * X[:, 0] - 1.8 * X[:, 1] + 1.3 * X[:, 2] + 0.8 * X[:, 3] + 0.5 * X[:, 8] - 0.6
    X[batch >= 2, 0] += 1.3
    X[batch >= 2, 2] *= 0.5
    X[batch >= 2, 5] += 0.9
    concept = -1.6 * X[:, 0] + 0.9 * X[:, 3] + 1.9 * X[:, 4] - 0.7 * X[:, 1] + 0.4 * X[:, 9] - 0.2
    logit = np.where(batch >= 4, concept, base)
    y = rng.binomial(1, _sigmoid(logit + rng.normal(0, 0.35, n)))

    df = pd.DataFrame(X, columns=FEATURES)
    df.insert(0, "sample_id", [f"s{i:06d}" for i in range(n)])
    df.insert(1, "batch", batch)
    df["label"] = y

    ref = df[df["batch"] == 0].drop(columns=["batch"]).reset_index(drop=True)
    ref.to_csv(out_dir / "reference.csv", index=False)
    streams = []
    for b in range(1, shards):
        part = df[df["batch"] == b].drop(columns=["batch"]).reset_index(drop=True)
        p = out_dir / f"stream_{b:02d}.csv"
        part.to_csv(p, index=False)
        streams.append(p)
    return {"reference": out_dir / "reference.csv", "streams": streams, "n": n, "shards": shards}


def load_frame(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def feature_columns(df: pd.DataFrame, cfg: Config) -> list[str]:
    exclude = {cfg.target, cfg.id_column, "batch", "timestamp", "ts"}
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def load_streams(cfg: Config) -> list[Path]:
    return sorted(cfg.paths.data_dir.glob(cfg.paths.stream_glob))


def load_reference(cfg: Config) -> pd.DataFrame:
    return load_frame(cfg.paths.reference_csv)
