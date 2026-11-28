"""本地 agent 实验台的数据与评分：只读假平台的数据格式。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from baselines.data import flatten
from baselines.model import Model

WORKSPACE = Path(__file__).resolve().parents[3]
DEFAULT_PKG = WORKSPACE / "cpu-b-rul-20261110-v1"
DEFAULT_HIDDEN = WORKSPACE / "20261125-harnessv2" / "frozen_hidden" / "B_hidden.jsonl"


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def rows_to_xy(rows: list[dict[str, Any]]) -> tuple[list[str], np.ndarray, np.ndarray]:
    paths, y = None, []
    xs = []
    for row in rows:
        paths_i, vec = flatten(row["inputs"])
        paths = paths or paths_i
        if paths_i != paths:
            raise ValueError("输入特征顺序不一致")
        xs.append(vec)
        y.append(float(row["answer"]))
    return paths or [], np.asarray(xs, dtype=float), np.asarray(y, dtype=float)


def score_checkpoint(checkpoint: str | Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    model = Model.load(checkpoint)
    paths, x, y = rows_to_xy(rows)
    if paths != model.meta["paths"]:
        raise ValueError("checkpoint 特征路径与数据不一致")
    pred = model.predict(x).reshape(-1)
    result = {
        "rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
        "mae": float(np.mean(np.abs(pred - y))),
        "corr": float(np.corrcoef(pred, y)[0, 1]) if len(y) > 2 else 0.0,
        "pred_mean": float(pred.mean()),
        "target_mean": float(y.mean()),
        "rows": int(len(y)),
    }
    result["per_bearing"] = _per_bearing(rows, pred, y)
    return result


def _per_bearing(rows: list[dict[str, Any]], pred: np.ndarray, y: np.ndarray) -> dict[str, float]:
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        key = str((row.get("meta") or {}).get("bearing") or "")
        groups.setdefault(key, []).append(i)
    return {
        key: float(np.sqrt(np.mean((pred[idx] - y[idx]) ** 2)))
        for key, idx in sorted(groups.items()) if key
    }


def lobo_solution(solution: str | Path, workdir: str | Path, train_path: str | Path,
                  bearings: list[str] | None = None, timeout_s: int = 300) -> dict[str, Any]:
    """对当前 solution.py 做留一轴承评分；不碰隐藏集，也不写 checkpoint。"""
    import os
    import subprocess
    import sys

    rows = load_rows(train_path)
    solution = Path(solution).resolve()
    bearings = bearings or sorted({str((r.get("meta") or {}).get("bearing")) for r in rows
                                  if (r.get("meta") or {}).get("bearing")})
    env = dict(os.environ)
    env["LAB_TRAIN"] = str(train_path)
    env["PYTHONPATH"] = str(Path(workdir).resolve()) + os.pathsep + env.get("PYTHONPATH", "")
    scores: dict[str, float] = {}
    for bearing in bearings:
        proc = subprocess.run(
            [sys.executable, str(solution), "--holdout", bearing, "--no-save"],
            cwd=str(workdir), env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout_s,
        )
        if proc.returncode != 0:
            return {"status": "error", "bearing": bearing, "stderr": proc.stderr[-800:]}
        try:
            scores[bearing] = float(json.loads(proc.stdout.strip().splitlines()[-1])["score"])
        except (KeyError, ValueError, IndexError) as exc:
            return {"status": "error", "bearing": bearing, "stderr": f"{type(exc).__name__}: {exc}"}
    vals = list(scores.values())
    return {
        "status": "ok",
        "scores": {k: round(v, 3) for k, v in scores.items()},
        "mean": round(float(np.mean(vals)), 3),
        "worst": round(float(np.max(vals)), 3),
    }


def split_meta(rows: list[dict[str, Any]]) -> dict[str, Any]:
    bearings = [str((r.get("meta") or {}).get("bearing") or "") for r in rows]
    snapshots = [int((r.get("meta") or {}).get("snapshot") or 0) for r in rows]
    return {"bearings": sorted(set(bearings)), "snapshots": {"min": min(snapshots), "max": max(snapshots)}}
