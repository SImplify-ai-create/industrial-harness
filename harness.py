"""官方 SDK 入口；本地假平台/无 SDK 环境自动退回内置 JSONL predict。

平台用法：python harness.py describe | train | predict
- 装了 contest_harness 时走官方 CLI（比赛镜像内路径）；
- 没装时用本文件的本地实现，形状与假平台要求一致（stdin/stdout JSONL）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _local_main(argv: list[str]) -> int:
    import contest_submission
    from types import SimpleNamespace

    cmd = argv[1] if len(argv) > 1 else "describe"
    if cmd == "describe":
        print(json.dumps({
            "protocol": "contest.harness.workspace.v2",
            "tasks": ["classification", "regression"],
            "entry": "harness.py",
            "mode": "local-predict",
        }, ensure_ascii=False))
        return 0
    if cmd == "train":
        print("train 必须由平台调用 contest_submission.train(rnd)", file=sys.stderr)
        return 3
    if cmd != "predict":
        print("usage: harness.py describe|train|predict", file=sys.stderr)
        return 2

    artifact = os.environ.get("CONTEST_ARTIFACT_PATH") or ""
    model_dir = os.environ.get("CONTEST_MODEL_DIR") or (
        str(Path(artifact).parent) if artifact else str(ROOT)
    )
    rows = [json.loads(line) for line in sys.stdin if line.strip()]
    samples = [SimpleNamespace(
        task=row.get("task") or os.environ.get("CONTEST_TASK"),
        inputs=row.get("inputs"),
    ) for row in rows]
    outputs = contest_submission.predict_batch(samples, model_dir)
    for row, output in zip(rows, outputs):
        sys.stdout.write(json.dumps({"id": row.get("id"), "outputs": output}, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return 0


def main(argv: list[str]) -> int:
    try:
        from contest_harness.cli import main as sdk_main
    except ImportError:
        return _local_main(argv)
    return sdk_main(argv)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
