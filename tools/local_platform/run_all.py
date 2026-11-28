# -*- coding: utf-8 -*-
"""三线统一入口：一条命令在本地假平台上把 A/B/C 各跑 10 轮，与官方口径对齐。

- 每条线就是 host.py 的十轮循环：每轮只产出一个候选、只回公开片一个标量；
- --hidden：隐藏代理只在每条线第 10 轮结束后各评一次（经 tools/freeze_eval.py），中途不评；
- 结束后把三线 state 工作区里的逐轮账本并入仓库 state/experiments.jsonl，供提示词自进化的触发指纹使用；
- --evolve：随后跑一次 submission 提示词自进化（账本变了才会真正回放，否则跳过）。

需要 PYTRIO_API_KEY 才会真正调用模型；没有 key 时模型回复为空，本轮按无效回复直接失败。

用法：
  py tools\\local_platform\\run_all.py --app . --out outputs\\local_10 --hidden
  py tools\\local_platform\\run_all.py --app . --out outputs\\local_10 --hidden --evolve
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import host

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import contest_submission as cs  # noqa: E402

LINES = ("A", "B", "C")
# 起点包根目录：环境变量优先，否则用本机默认位置
DEFAULT_PKG = os.environ.get("CONTEST_PKG_ROOT") or r"D:\信我全队\20261125-harnessv2\20261125-qwen训练"


def _rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def merge_ledger(out_root, lines, repo=ROOT):
    """把各线 state 工作区的逐轮账本并入仓库账本；同一轮（同 model_call_id）只留一条。"""
    target = Path(repo) / "state" / cs.LEDGER_NAME
    existing = _rows(target)
    seen = {(row.get("dataset_key"), row.get("round_index"), row.get("model_call_id")) for row in existing}
    added = 0
    with target.open("a", encoding="utf-8") as stream:
        for line in lines:
            for row in _rows(Path(out_root) / line / "state" / cs.LEDGER_NAME):
                key = (row.get("dataset_key"), row.get("round_index"), row.get("model_call_id"))
                if row.get("stage") == cs.LEDGER_STAGE and key not in seen:
                    seen.add(key)
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    added += 1
    return added


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--app", default=str(ROOT), help="被测 harness 目录（含 contest_submission.py）")
    ap.add_argument("--out", required=True, help="输出根目录（下分 A/B/C）")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--lines", default=",".join(LINES), help="要跑的线，逗号分隔")
    ap.add_argument("--hidden", action="store_true", help="第 10 轮后评一次本地隐藏代理")
    ap.add_argument("--evolve", action="store_true", help="结束后跑 submission 提示词自进化")
    ap.add_argument("--pkg", default=DEFAULT_PKG, help="起点包根目录（包含 cpu-a/b/c-* 子目录）")
    args = ap.parse_args()
    lines = [item.strip().upper() for item in args.lines.split(",") if item.strip()]
    if args.hidden and args.rounds != 10:
        ap.error("--hidden 只能在第 10 轮之后评一次：请用 --rounds 10")
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = {"out": str(out_root), "rounds": args.rounds, "hidden": args.hidden, "lines": {}}
    for line in lines:
        result = host.run(line, args.rounds, args.app, out_root, hidden=args.hidden, pkg_root=Path(args.pkg))
        summary["lines"][line] = {"wall_seconds": result["wall_seconds"], "final_selected": result["final_selected"],
                                  "rounds": [{k: item[k] for k in ("round", "public", "adopted", "seconds")}
                                             for item in result["rounds"]],
                                  **({"local_hidden_proxy": {k: v for k, v in result["local_hidden_proxy"].items()
                                                              if k in ("macro_f1", "rmse", "mae", "per_class_f1")}}
                                     if args.hidden else {})}
    summary["ledger_rows_merged"] = merge_ledger(out_root, lines)
    if args.evolve:
        proc = subprocess.run([sys.executable, str(ROOT / "tools" / "evolve_prompts.py"), "--channel", "submission"],
                              cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        summary["evolve"] = next((json.loads(line) for line in reversed((proc.stdout or "").splitlines())
                                  if line.startswith("{")), {"status": "failed", "stderr": proc.stderr[-2000:]})
        print("[evolve] %s" % json.dumps(summary["evolve"], ensure_ascii=False), flush=True)
    (out_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": str(out_root / "summary.json"),
                      "final_public_metric": {line: summary["lines"][line]["final_selected"]["public_metric"]
                                              for line in lines},
                      "ledger_rows_merged": summary["ledger_rows_merged"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
