# -*- coding: utf-8 -*-
"""用选手包自带的官方 predict 入口给产物打分（假平台的“平台侧评测”）。

只输出 platform 会回的那一个标量；辅助指标仅本地记账用。
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent / "app"
PY = sys.executable


def set_app_dir(path):
    """指定被评测的 harness 目录（含 harness.py 与 contest_submission.py）。"""
    global APP_DIR
    APP_DIR = Path(path).resolve()

TASKS = {"A": "classification", "B": "regression", "C": "regression"}
PRIMARY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}


def predict_rows(artifact_path, rows, dataset_key):
    """rows: 可迭代的 dict（含 id/task/inputs）。返回逐行 outputs 列表。

    输入/输出走临时文件而不是管道，避免大切片（C 线 2.3 万行）时的管道死锁。
    """
    import tempfile
    rows = list(rows)
    payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows)
    env = dict(os.environ)
    env.update({
        "CONTEST_ARTIFACT_PATH": str(artifact_path),
        "CONTEST_MODEL_DIR": str(Path(artifact_path).parent),
        "CONTEST_DATASET_KEY": dataset_key,
        "CONTEST_TASK": TASKS[dataset_key],
        "PYTHONPATH": str(APP_DIR) + os.pathsep + env.get("PYTHONPATH", ""),
        "PYTHONIOENCODING": "utf-8",
    })
    with tempfile.TemporaryDirectory(prefix="fakeplat-") as tmp:
        tmp = Path(tmp)
        in_path, out_path, err_path = tmp / "in.jsonl", tmp / "out.jsonl", tmp / "err.txt"
        in_path.write_text(payload, encoding="utf-8")
        with open(in_path, "rb") as fin, open(out_path, "wb") as fout, open(err_path, "wb") as ferr:
            proc = subprocess.run(
                [PY, str(APP_DIR / "harness.py"), "predict"],
                stdin=fin, stdout=fout, stderr=ferr,
                env=env, cwd=str(APP_DIR), timeout=1800,
            )
        if proc.returncode != 0:
            tail = err_path.read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError("predict 失败 rc=%s\n%s" % (proc.returncode, tail))
        out = []
        with open(out_path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    out.append(json.loads(line)["outputs"])
    if len(out) != len(rows):
        raise RuntimeError("predict 行数不符：输入 %d，输出 %d" % (len(rows), len(out)))
    return out


def predict_file(artifact_path, jsonl_path, dataset_key):
    rows = []
    with open(jsonl_path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return predict_rows(artifact_path, rows, dataset_key), rows


def macro_f1(y_true, y_pred, classes):
    tp = {c: 0 for c in classes}
    fp = {c: 0 for c in classes}
    fn = {c: 0 for c in classes}
    for t, p in zip(y_true, y_pred):
        if t == p:
            tp[t] = tp.get(t, 0) + 1
        else:
            fp[p] = fp.get(p, 0) + 1
            fn[t] = fn.get(t, 0) + 1
    scores = []
    for c in classes:
        denom = 2 * tp[c] + fp[c] + fn[c]
        scores.append(0.0 if denom == 0 else 2.0 * tp[c] / denom)
    return sum(scores) / len(classes)


def rmse(y_true, y_pred):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / len(y_true))


def mae(y_true, y_pred):
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true)


def nasa_score(y_true, y_pred):
    total = 0.0
    for a, b in zip(y_true, y_pred):
        d = b - a
        total += (math.exp(-d / 13.0) - 1.0) if d < 0 else (math.exp(d / 10.0) - 1.0)
    return total


def evaluate(artifact_path, jsonl_path, dataset_key):
    outputs, rows = predict_file(artifact_path, jsonl_path, dataset_key)
    if dataset_key == "A":
        labels = [max(item, key=lambda it: it["score"])["label"] for item in outputs]
        truth = [row["answer"] for row in rows]
        classes = sorted(set(truth))
        return {
            "rows": len(rows),
            "macro_f1": macro_f1(truth, labels, classes),
            "accuracy": sum(1 for a, b in zip(truth, labels) if a == b) / len(truth),
        }
    values = [float(item["value"]) for item in outputs]
    truth = [float(row["answer"]) for row in rows]
    result = {"rows": len(rows), "rmse": rmse(truth, values), "mae": mae(truth, values)}
    if dataset_key == "C":
        result["nasa"] = nasa_score(truth, values)
    return result
