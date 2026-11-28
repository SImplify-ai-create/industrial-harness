# -*- coding: utf-8 -*-
"""假平台的一轮进程：用选手包自己的 contest_submission.train(rnd) 跑一轮。

这里实现的 rnd 是按 SDK 1.0.5 的表面契约（parent/state/history/model/submit/finish）
写的本地宿主替身；训练侧代码一行未改。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

DEFAULT_APP = Path(__file__).resolve().parent.parent / "app"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import score  # noqa: E402

TASKS = {"A": "classification", "B": "regression", "C": "regression"}


class Receipt:
    def __init__(self, text, call_id):
        self.text = text
        self.call_id = call_id
        self.response = {"source": "stub", "content": text}
        self.model_name = "local-fake-stub"


class Parent:
    def __init__(self, root):
        self.root = str(root)
        self.checkpoint_paths = ["checkpoint.npz"]
        path = os.path.join(self.root, "checkpoint.npz")
        self.checkpoint_sha256 = hashlib.sha256(open(path, "rb").read()).hexdigest()

    def path(self, rel):
        return os.path.join(self.root, rel)


class DataView:
    def __init__(self, train_path, validation_path):
        self.train_path = train_path
        self.validation_path = validation_path


class FakeRnd:
    def __init__(self, args):
        self.round_index = args.round
        self.dataset_key = args.line
        self.task = {
            "public_projection": {
                "train": str(Path(args.public) / "train.jsonl"),
                "validation_path": str(Path(args.public) / "validation.jsonl"),
            },
            "dataset_key": args.line,
            "task": TASKS[args.line],
        }
        self.data = DataView(str(Path(args.public) / "train.jsonl"),
                             str(Path(args.public) / "validation.jsonl"))
        self.parent = Parent(args.parent)
        self.model_name = "local-fake-stub"
        self.max_output_tokens = 4096
        self.call_ids = []
        self._finished = False
        self.state_host = Path(args.state)
        self.work = Path(args.work)
        self.public = Path(args.public)
        self.history_path = Path(args.history)
        self.record = {"round": args.round, "line": args.line}
        self.submitted = None

    # ---- SDK 表面 ----
    def history(self):
        if not self.history_path.exists():
            return []
        out = []
        for line in self.history_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def model(self, messages, **kwargs):
        call_id = str(uuid.uuid4())
        self.call_ids.append(call_id)
        return Receipt("", call_id)

    def state_workspace(self, rel):
        target = Path(rel)
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)
        if self.state_host.exists():
            for item in self.state_host.iterdir():
                if item.is_file():
                    shutil.copyfile(item, target / item.name)
                elif item.is_dir():
                    shutil.copytree(item, target / item.name)
        return str(target)

    def save_state(self, path):
        src = Path(path)
        self.state_host.mkdir(parents=True, exist_ok=True)
        for item in self.state_host.iterdir():
            if item.is_file():
                item.unlink()
        for item in src.iterdir():
            if item.is_file():
                shutil.copyfile(item, self.state_host / item.name)
        return {"ok": True}

    def submit_candidate(self, payload_dir, **kwargs):
        artifact = Path(payload_dir) / "checkpoint.npz"
        metrics = score.evaluate(str(artifact), str(self.public / "validation.jsonl"), self.dataset_key)
        artifact_id = "model-%s-round-%02d-1" % (self.dataset_key, self.round_index)
        self.submitted = {
            "artifact_id": artifact_id,
            "payload_dir": str(payload_dir),
            "public": metrics,
            "hypothesis": kwargs.get("hypothesis"),
            "change_summary": kwargs.get("change_summary"),
            "seed": kwargs.get("seed"),
        }
        primary = score.PRIMARY[self.dataset_key]
        # 口径：只回当轮公开片的一个标量。
        return {"artifact_id": artifact_id, "validation": {primary: metrics[primary]}}

    def finish(self, **kwargs):
        self._finished = True
        # 与 SDK 1.0.5 的 round_complete 记录同一组字段（含 configuration），本地回执口径与官方一致。
        self.record["finish"] = {k: kwargs.get(k) for k in
                                 ("selected_artifact_id", "hypothesis", "change_summary",
                                  "reason", "configuration", "seed", "history_ids", "model_call_ids")}
        return {"ok": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=list(TASKS))
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--app", default=None,
                    help="harness 目录；缺省用 runner/../app")
    args = ap.parse_args()

    app_dir = Path(args.app).resolve() if args.app else DEFAULT_APP
    if not (app_dir / "contest_submission.py").exists():
        raise SystemExit("app 目录缺少 contest_submission.py：%s" % app_dir)
    if not (app_dir / "harness.py").exists():
        raise SystemExit("app 目录缺少 harness.py（本地评测入口）：%s" % app_dir)
    sys.path.insert(0, str(app_dir))
    score.set_app_dir(app_dir)
    import contest_submission  # noqa: E402 - 必须在改好 sys.path 之后导入

    os.environ["CONTEST_APP_DIR"] = str(app_dir)

    os.environ["CONTEST_WORKSPACE"] = args.work
    os.environ["CONTEST_DATA_DIR"] = args.public
    os.makedirs(args.work, exist_ok=True)

    rnd = FakeRnd(args)
    error = None
    try:
        contest_submission.train(rnd)
    except BaseException as exc:  # noqa: BLE001 - 要把失败如实落盘
        import traceback
        traceback.print_exc()
        error = "%s: %s" % (type(exc).__name__, exc)

    record = rnd.record
    record["error"] = error
    if rnd.submitted:
        record.update(rnd.submitted)
    Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    if error:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
