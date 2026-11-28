# -*- coding: utf-8 -*-
"""冻结评测（里程碑一次性开封）：隐藏代理集归档的 sha256 清单核对与只读打分。

隐藏集的位置与文件名只存在于本地清单（outputs/hidden_manifest.json，不随仓库发布），
仓库代码不携带任何隐藏集路径或目录布局：
- freeze 用 CONTEST_HIDDEN_SOURCE（待归档来源目录）+ CONTEST_HIDDEN_ARCHIVE（只读归档目录）；
- eval/audit 用 CONTEST_HIDDEN_ARCHIVE（归档目录），线号映射也来自清单。
本地隐藏集是自造的代理，数字不是官方成绩。

训练/选型代码（contest_submission.py、baselines/、harness/、knowledge_base/）不得引用隐藏集；
`audit` 会核对这一点。

用法：
  py tools\\freeze_eval.py freeze                      # 一次性：复制到只读归档并写 sha256 清单
  py tools\\freeze_eval.py --line C --ckpt <checkpoint.npz> [--out result.json]
  py tools\\freeze_eval.py audit
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
MANIFEST = REPO / "outputs" / "hidden_manifest.json"
RUNNER = REPO / "tools" / "local_platform" / "runner"
# 运行时图 = contest_submission.py 的全部 import 闭包（harness.py、baselines/*、knowledge_base/retriever.py）。
# harness/lab 是旧本地实验台，不在比赛路径上，只告知不判失败。
AUDIT_SCOPE = {"runtime": ["harness.py", "contest_submission.py", "baselines", "knowledge_base"], "lab": ["harness"]}
# 只匹配路径形式的引用；网络宽度参数 `hidden=32` 不算。
FORBIDDEN = re.compile(r"_hidden\.jsonl|fake_platform|frozen_hidden|[\\/]hidden[\\/.\"']|hidden_(a|b|c|set|data|path)", re.IGNORECASE)

sys.path.insert(0, str(RUNNER))
import score  # noqa: E402


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _archive():
    value = os.environ.get("CONTEST_HIDDEN_ARCHIVE", "")
    if not value:
        raise SystemExit("需要 CONTEST_HIDDEN_ARCHIVE 指向本地隐藏归档目录（仓库不携带该路径）")
    return Path(value)


def freeze():
    source = Path(os.environ.get("CONTEST_HIDDEN_SOURCE") or "")
    archive = _archive()
    if not source.is_dir():
        raise SystemExit("freeze 需要 CONTEST_HIDDEN_SOURCE 指向待归档来源目录")
    archive.mkdir(parents=True, exist_ok=True)
    files = {}
    for file in sorted(source.glob("*.jsonl")):
        digest = sha256(file)
        target = archive / file.name
        if target.exists():
            if sha256(target) != digest:
                raise SystemExit("%s 已存在但与来源不一致，拒绝覆盖" % target)
        else:
            shutil.copyfile(file, target)
        os.chmod(target, 0o444)
        # 线号取文件名首段（约定），路径与文件名只落本地清单，不进仓库
        files[file.name] = {"line": file.stem.split("_")[0].upper(), "sha256": digest,
                            "bytes": target.stat().st_size}
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps({"archive": str(archive), "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    "note": "本地隐藏代理集，不是官方隐藏集；本清单不随仓库发布",
                                    "files": files},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    return files


def hidden_path(line):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entry = next((item for item in manifest["files"].values() if item.get("line") == line), None)
    if entry is None:
        raise SystemExit("清单里没有 %s 线的隐藏归档（先 freeze 或核对 outputs/hidden_manifest.json）" % line)
    path = Path(manifest["archive"]) / next(name for name, item in manifest["files"].items()
                                             if item is entry)
    if sha256(path) != entry["sha256"]:
        raise SystemExit("隐藏归档 %s 的 sha256 与清单不符" % path)
    return path, entry


def evaluate(line, checkpoint, app=REPO):
    score.set_app_dir(app)
    path, manifest = hidden_path(line)
    started = time.time()
    outputs, rows = score.predict_file(str(checkpoint), str(path), line)
    result = {"line": line, "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint),
              "hidden_sha256": manifest["sha256"], "rows": len(rows), "seconds": round(time.time() - started, 2)}
    if line == "A":
        labels = [max(item, key=lambda it: it["score"])["label"] for item in outputs]
        truth = [row["answer"] for row in rows]
        classes = sorted(set(truth))
        result.update(macro_f1=score.macro_f1(truth, labels, classes),
                      accuracy=sum(1 for a, b in zip(truth, labels) if a == b) / len(truth))
        result["per_class_f1"] = {c: score.macro_f1(truth, labels, [c]) for c in classes}
        result["truth_class_counts"] = {c: truth.count(c) for c in classes}
    else:
        values = [float(item["value"]) for item in outputs]
        truth = [float(row["answer"]) for row in rows]
        result.update(rmse=score.rmse(truth, values), mae=score.mae(truth, values))
        result["truth_target"] = {"mean": sum(truth) / len(truth), "min": min(truth), "max": max(truth)}
        result["prediction_mean"] = sum(values) / len(values)
        if line == "C":
            result["nasa"] = score.nasa_score(truth, values)
    return result


def audit():
    result = {}
    for scope, names in AUDIT_SCOPE.items():
        hits = []
        for name in names:
            target = REPO / name
            files = sorted(target.rglob("*.py")) if target.is_dir() else [target]
            for file in files:
                for number, text in enumerate(file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if FORBIDDEN.search(text):
                        hits.append("%s:%d" % (file.relative_to(REPO), number))
        result[scope] = {"scope": names, "hits": hits, "clean": not hits}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", nargs="?", default="eval", choices=["freeze", "eval", "audit"])
    ap.add_argument("--line", choices=["A", "B", "C"])
    ap.add_argument("--ckpt")
    ap.add_argument("--app", default=str(REPO))
    ap.add_argument("--out")
    args = ap.parse_args()
    if args.command == "freeze":
        result = freeze()
    elif args.command == "audit":
        result = audit()
    else:
        if not args.line or not args.ckpt:
            ap.error("eval 需要 --line 和 --ckpt")
        result = evaluate(args.line, args.ckpt, Path(args.app))
        result["audit"] = audit()
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
