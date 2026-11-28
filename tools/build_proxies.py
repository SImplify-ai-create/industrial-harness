# -*- coding: utf-8 -*-
"""建三线代理验证集清单（W1.2）：固定 id 列表与 sha256，落 benchmarks/manifest.json。

只读公开 train/validation，不读隐藏集。比赛代码按同一规则在线计算代理口径，
tests/test_proxy.py 核对两边的 id 与 sha256 一致。

用法：py tools\\build_proxies.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines.data import read_dataset  # noqa: E402
from baselines.proxy import BEARING, balanced_indices, groups_from_ids, unit_folds  # noqa: E402
from freeze_eval import hidden_path  # noqa: E402 - 只取隐藏文件 sha，不读内容

PKG = Path(os.environ.get("CONTEST_PKG_ROOT", str(REPO.parent)))
LINES = {"A": ("cpu-a-guide-20261110-v1", "classification"), "B": ("cpu-b-rul-20261110-v1", "regression"),
         "C": ("cpu-c-guide-20261110-v1", "regression")}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def line_ids(line, cap=100):
    package, task = LINES[line]
    config = json.loads((REPO / "baselines" / "configs" / (line + ".json")).read_text(encoding="utf-8"))
    kwargs = {"classes": config["classes"]} if task == "classification" else {}
    train = read_dataset(PKG / package / "public" / "train.jsonl", task, **kwargs)
    validation = read_dataset(PKG / package / "public" / "validation.jsonl", task, expected_paths=train["paths"], **kwargs)
    return train, validation


def build(line):
    train, validation = line_ids(line)
    entry = {"source": {"train_sha256": train["sha256"], "validation_sha256": validation["sha256"]}}
    if line == "A":
        index = balanced_indices(validation["y"], 100)
        ids = [validation["ids"][i] for i in index]
        counts = {}
        for i in index:
            label = validation["y"][i]
            counts[label] = counts.get(label, 0) + 1
        entry.update(name="A_bal", rule="validation 中每类按文件顺序取前 100 个样本，macro-F1",
                      rows=len(ids), rows_per_class={str(k): v for k, v in sorted(counts.items())},
                      ids_sha256=sha(json.dumps(ids)), ids=ids)
    elif line == "B":
        ids = train["ids"] + validation["ids"]
        groups = groups_from_ids(ids, BEARING)
        members = {}
        for identity, group in zip(ids, groups.tolist()):
            members.setdefault(group, []).append(identity)
        entry.update(name="B_lobo", rule="train+validation 共 12 个轴承，留一轴承：其余轴承训练、留出轴承算 RMSE；汇总逐轴承均值、最差、末段 K 行",
                     tail_k=[50, 100, 150], groups={g: {"rows": len(v), "ids_sha256": sha(json.dumps(v))} for g, v in sorted(members.items())},
                     ids_sha256=sha(json.dumps(ids)))
    else:
        folds, fold_of = unit_folds(train["ids"], 5)
        ids = train["ids"]
        entry.update(name="C_group", rule="train 的 496 台发动机按名称排序后 5 折稳定分组（同一台发动机同一折）；分组 CV 只用于离线选配方，比赛内用公开验证（本身就是按发动机留出）",
                     folds={str(k): int((folds == k).sum()) for k in range(5)}, unit_count=len(fold_of),
                     units_sha256=sha(json.dumps(fold_of, sort_keys=True)), ids_sha256=sha(json.dumps(ids)))
    return entry


def main():
    out = REPO / "benchmarks"
    out.mkdir(exist_ok=True)
    manifest = {"note": "代理验证集只由公开数据构成；不是隐藏集。hidden_sha256 仅用于确认隐藏归档未被改动。", "lines": {}}
    for line in LINES:
        entry = build(line)
        entry["hidden_sha256"] = hidden_path(line)[1]["sha256"]
        (out / (entry["name"] + ".json")).write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest["lines"][line] = {k: v for k, v in entry.items() if k not in ("ids", "groups")}
        manifest["lines"][line]["file"] = entry["name"] + ".json"
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for line, entry in manifest["lines"].items():
        print(line, entry["name"], entry["rows"] if "rows" in entry else entry.get("unit_count"), entry["ids_sha256"][:16])


if __name__ == "__main__":
    main()
