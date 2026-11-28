# -*- coding: utf-8 -*-
"""Local 10-round driver around the fake platform's round_worker + score modules.

Unlike runner/host.py it writes everything under its own output root (existing fake_platform outputs are
never touched) and only evaluates the hidden slice when --hidden is passed.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "runner"
PKG = Path(os.environ.get("CONTEST_PKG_ROOT", str(Path(__file__).resolve().parents[3])))
# 每条线对应的起点包目录名；隐藏代理集只由 tools/freeze_eval.py 管理，这里不出现其文件名。
CONFIG = {"A": "cpu-a-guide-20261110-v1",
          "B": "cpu-b-rul-20261110-v1",
          "C": "cpu-c-guide-20261110-v1"}
sys.path.insert(0, str(RUNNER))
import score  # noqa: E402


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(line, rounds, app, out_root, hidden=False, pkg_root=PKG):
    app = Path(app).resolve()
    score.set_app_dir(app)
    pkg = Path(pkg_root) / CONFIG[line]
    run_dir = Path(out_root) / line
    if run_dir.exists():
        shutil.rmtree(run_dir)
    (run_dir / "logs").mkdir(parents=True)
    state = run_dir / "state"
    state.mkdir()
    history = run_dir / "history.jsonl"
    history.write_text("", encoding="utf-8")
    primary = score.PRIMARY[line]
    parent, timeline = pkg, []
    parent_metric = score.evaluate(str(pkg / "checkpoint.npz"), str(pkg / "public" / "validation.jsonl"), line)[primary]
    t0 = time.time()
    for r in range(1, rounds + 1):
        work = run_dir / ("round-%02d" % r)
        out = run_dir / ("receipt-%02d.json" % r)
        cmd = [sys.executable, str(Path(__file__).resolve().parent / "worker.py"), "--line", line, "--round", str(r),
               "--parent", str(parent), "--parent-metric", repr(parent_metric),
               "--state", str(state), "--work", str(work),
               "--public", str(pkg / "public"), "--history", str(history), "--out", str(out), "--app", str(app)]
        started = time.time()
        with open(run_dir / "logs" / ("round-%02d.log" % r), "wb") as handle:
            proc = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT)
        elapsed = time.time() - started
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError("%s round %d failed rc=%s" % (line, r, proc.returncode))
        rec = json.loads(out.read_text(encoding="utf-8"))
        if rec.get("error"):
            raise RuntimeError("%s round %d error: %s" % (line, r, rec["error"]))
        selected = (rec.get("finish") or {}).get("selected_artifact_id")
        # 两段式协议：agent 选 parent / skip / 既有产物时不提交候选，回执里就没有 artifact_id。
        submitted = rec.get("artifact_id")
        adopted = bool(submitted) and selected == submitted
        if adopted:
            # 平台语义：没有自动闸门。agent 选 candidate 就用候选替换父产物，选 parent 则父链保持不动。
            parent = rec["payload_dir"]
            parent_metric = rec["public"][primary]
        with open(history, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"id": submitted or "keep-%s-round-%02d" % (line, r), "round_index": r,
                                     "selected_artifact_id": selected,
                                     "hypothesis": rec.get("hypothesis"),
                                     "change_summary": rec.get("change_summary"),
                                     "artifact_id": submitted}, ensure_ascii=False) + "\n")
        public = rec["public"] if adopted else {primary: parent_metric}
        timeline.append({"round": r, "artifact_id": submitted, "selected_artifact_id": selected,
                         "public": public, "adopted": adopted,
                         "seconds": round(elapsed, 2), "checkpoint_sha256": digest(Path(parent) / "checkpoint.npz")})
        print("[%s] round %d: selected=%s %s (%.2fs)" % (
            line, r, selected, json.dumps(public), elapsed), flush=True)
    result = {"line": line, "app_dir": str(app), "rounds": timeline,
              "wall_seconds": round(time.time() - t0, 2),
              # 第 10 轮结束后真正被选中的产物及其公开主指标（agent 选 parent 的轮次不换父产物）
              "final_selected": {"checkpoint": str(Path(parent) / "checkpoint.npz"), "public_metric": parent_metric,
                                 "adopted_rounds": [item["round"] for item in timeline if item["adopted"]]}}
    final = str(Path(parent) / "checkpoint.npz")
    if hidden:
        # 隐藏代理只经 tools/freeze_eval.py 评：先核对冻结归档的 sha256，再走选手包的 predict 入口。
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import freeze_eval  # noqa: E402

        result["local_hidden_proxy"] = freeze_eval.evaluate(line, final, app)
    out_file = Path(out_root) / ("result_%s.json" % line)
    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"line": line, "wall": result["wall_seconds"],
                      **({"hidden": {k: v for k, v in result["local_hidden_proxy"].items() if k in ("macro_f1", "rmse", "mae", "per_class_f1")}}
                         if hidden else {})}, ensure_ascii=False))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=list(CONFIG))
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--app", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", action="store_true")
    ap.add_argument("--pkg", default=str(PKG), help="起点包根目录（包含 cpu-a/b/c-* 子目录）")
    args = ap.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    run(args.line, args.rounds, args.app, args.out, hidden=args.hidden, pkg_root=Path(args.pkg))


if __name__ == "__main__":
    main()

