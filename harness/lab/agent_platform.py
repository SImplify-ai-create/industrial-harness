"""Agent 本地实验台：复用假平台的数据/输入格式，但由编码 agent 自己改代码出候选。

和旧假平台的区别：
- 不再调用 contest_submission.train 里的规则兜底训练；
- 每轮把「改哪个参数/哪段代码」交给 LLM agent，由它调用工具并跑评估；
- 平台只负责给数据、评候选、记账；隐藏集只用于事后报告，不进入 agent 上下文。
"""

from __future__ import annotations

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agent import CodingAgent, seed_workspace
from ..config import Config
from ..lesson_bank import LessonBank
from ..llm import LLMClient
from .scoring import (DEFAULT_HIDDEN, DEFAULT_PKG, load_rows, lobo_solution,
                      score_checkpoint, split_meta)

TASK_TEMPLATE = """你是工业 RUL 模型工程师。目标：降低 B 线验证集 RMSE（越低越好，不是越高）。

工作区里已有 solution.py：它按轴承等量采样后训练一个小 MLP，运行
`py solution.py --out candidate` 会训练、保存 candidate/checkpoint.npz，并打印
{{"metric":"rmse","score":...}}。数据路径已在环境变量 LAB_TRAIN / LAB_VAL 里。

当前 solution.py（已经给你，不要再 read_file）：
```python
{code}
```

当前最好验证 RMSE：{best}
最近几轮进展：{history}

要求：
1. solution.py 已经在上面给你了，不要重复读取，直接基于它改；
2. 每次只改一个点（采样上限、hidden、epochs、lr、batch、输出校准等），一次只改一处；
3. 改完必须 run_cmd 跑 `py solution.py --out candidate`，确认打印了新的 RMSE；
4. 确认有效后 finish，并在 summary 里写清改了什么、RMSE 从多少到多少；
5. 不要改数据文件，不要联网，不要安装依赖。
"""


@dataclass
class LabRound:
    round: int
    status: str
    public: dict[str, Any] | None
    hidden: dict[str, Any] | None
    checkpoint: str | None
    steps: int
    lobo_mean: float | None = None


class AgentLab:
    def __init__(self, cfg: Config, llm: LLMClient, line: str = "B",
                 pkg: str | Path | None = None, hidden: str | Path | None = None,
                 workdir: str | Path | None = None, max_steps: int = 6,
                 fresh: bool = False, lobo: bool = True):
        if line != "B":
            raise ValueError("当前实验台只接 B 线（回归 + 假平台数据格式）")
        if llm is None or not llm.available:
            raise RuntimeError("agent 实验台需要可用的模型后端，不允许规则兜底")
        self.cfg = cfg
        self.llm = llm
        if cfg.llm.max_tokens < 2048:
            from dataclasses import replace

            cfg.llm = replace(cfg.llm, max_tokens=2048)
            llm.cfg = cfg.llm
        self.line = line
        self.pkg = Path(pkg or os.environ.get("LAB_PKG") or DEFAULT_PKG)
        self.hidden_path = Path(hidden or os.environ.get("LAB_HIDDEN") or DEFAULT_HIDDEN)
        self.workdir = Path(workdir or (cfg.paths.state_dir / "lab" / line)).resolve()
        self.template = Path(__file__).resolve().parent / "workspace"
        self.max_steps = max_steps
        self.fresh = fresh
        self.lobo = lobo

        self.train_path = self.pkg / "public" / "train.jsonl"
        self.val_path = self.pkg / "public" / "validation.jsonl"
        for path in (self.train_path, self.val_path):
            if not path.is_file():
                raise FileNotFoundError(f"缺少假平台数据：{path}")

    def prepare(self) -> dict[str, Any]:
        if self.fresh and self.workdir.exists():
            shutil.rmtree(self.workdir)
        info = seed_workspace(self.template, self.workdir)
        os.environ["LAB_TRAIN"] = str(self.train_path)
        os.environ["LAB_VAL"] = str(self.val_path)
        os.environ["HARNESS_ROOT"] = str(self.cfg.paths.root)
        return info

    def current_best(self) -> float | None:
        scores = [r.get("public", {}).get("rmse") for r in self._records() if r.get("public")]
        return min(scores) if scores else None

    def run(self, rounds: int = 2) -> dict[str, Any]:
        seeded = self.prepare()
        val_rows = load_rows(self.val_path)
        hidden_rows = load_rows(self.hidden_path) if self.hidden_path.is_file() else []
        history: list[LabRound] = []

        for i in range(1, rounds + 1):
            best = self.current_best()
            hist = "；".join(
                f"第{r.round}轮 {r.status} public={None if not r.public else round(r.public['rmse'], 1)} "
                f"最差轴承={None if not r.public else round(max(r.public.get('per_bearing', {'x': 0}).values()), 1)} "
                f"LOBO={None if not getattr(r, 'lobo_mean', None) else r.lobo_mean}"
                for r in history[-3:]
            ) or "暂无"
            if (len(history) >= 2 and history[-1].public and history[-2].public
                    and abs(history[-1].public["rmse"] - history[-2].public["rmse"]) < 1e-9):
                hist += "；注意：上一轮候选与之前完全相同（没有产生有效修改），这一轮必须换一个不同的点"
            code = (self.workdir / "solution.py").read_text(encoding="utf-8")[:4000]
            prompt = TASK_TEMPLATE.format(
                code=code,
                best="暂无" if best is None else round(best, 3),
                history=hist,
            )
            agent = CodingAgent(
                self.cfg, self.workdir, self.llm,
                lessons=self._lessons(),
                eval_cmd="py solution.py --out candidate",
                max_steps=self.max_steps,
                max_debug_depth=2,
                maximize=False,
                seed=self.cfg.loop.seed + i,
                tree_path=self.workdir / "agent_tree.json",
                timeout_s=300,
            )
            started = time.time()
            outcome = agent.run(prompt)
            ckpt = self.workdir / "candidate" / "checkpoint.npz"
            public = hidden = lobo = None
            if ckpt.is_file():
                public = score_checkpoint(ckpt, val_rows)
                if hidden_rows:
                    hidden = score_checkpoint(ckpt, hidden_rows)
                if self.lobo:
                    lobo = lobo_solution(self.workdir / "solution.py", self.workdir, self.train_path)
            else:
                ckpt = None

            record = {
                "round": i,
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "agent_status": outcome.status,
                "steps": outcome.steps,
                "seconds": round(time.time() - started, 1),
                "eval": outcome.eval,
                "public": public,
                "hidden": hidden,
                "lobo": lobo,
                "checkpoint": str(ckpt) if ckpt else None,
                "node": outcome.node,
            }
            self._append(record)
            history.append(LabRound(i, outcome.status, public, hidden,
                                    str(ckpt) if ckpt else None, outcome.steps,
                                    lobo.get("mean") if lobo and lobo.get("status") == "ok" else None))

            archive = self.workdir / "archive" / f"round-{i:02d}"
            archive.mkdir(parents=True, exist_ok=True)
            shutil.copy2(self.workdir / "solution.py", archive / "solution.py")
            (archive / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
            if ckpt:
                shutil.copy2(ckpt, archive / "checkpoint.npz")

        final = self._select_and_retrain(val_rows, hidden_rows)
        return {
            "line": self.line,
            "workdir": str(self.workdir),
            "seeded": seeded,
            "rounds": [r.__dict__ for r in history],
            "best_public": self.current_best(),
            "final": final,
            "hidden_note": "hidden 只做事后报告，未进入 agent 上下文，也不参与选优",
            "llm": self.llm.stats(),
        }

    def _select_and_retrain(self, val_rows: list[dict[str, Any]],
                            hidden_rows: list[dict[str, Any]]) -> dict[str, Any] | None:
        archives = sorted((self.workdir / "archive").glob("round-*"))
        ranked = []
        for folder in archives:
            metrics = folder / "metrics.json"
            if not metrics.is_file():
                continue
            data = json.loads(metrics.read_text(encoding="utf-8"))
            lobo = (data.get("lobo") or {})
            public = data.get("public") or {}
            per_bearing = public.get("per_bearing") or {}
            if per_bearing:
                # 公开验证片的“最差轴承”比全局 RMSE 更接近隐藏集目标
                worst = max(per_bearing.values())
                key = (0, worst, lobo.get("mean") if lobo.get("status") == "ok" else float("inf"))
            elif lobo.get("status") == "ok":
                key = (1, lobo["mean"], 0.0)
            else:
                continue
            ranked.append((key, folder))
        if not ranked:
            return None
        ranked.sort(key=lambda item: item[0])
        chosen = ranked[0][1]

        shutil.copy2(chosen / "solution.py", self.workdir / "solution.py")
        final_dir = self.workdir / "final"
        import subprocess
        import sys

        env = dict(os.environ)
        env["LAB_TRAIN"] = str(self.train_path)
        env["LAB_VAL"] = str(self.val_path)
        env["HARNESS_ROOT"] = str(self.cfg.paths.root)
        proc = subprocess.run([sys.executable, "solution.py", "--out", str(final_dir)],
                              cwd=str(self.workdir), env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=600)
        out: dict[str, Any] = {
            "selected_round": chosen.name,
            "select_by": "worst_validation_bearing" if ranked[0][0][0] == 0 else "lobo",
            "retrain_stdout": proc.stdout[-800:],
        }
        ckpt = final_dir / "checkpoint.npz"
        if ckpt.is_file():
            out["public"] = score_checkpoint(ckpt, val_rows)
            if hidden_rows:
                out["hidden"] = score_checkpoint(ckpt, hidden_rows)
        else:
            out["stderr"] = proc.stderr[-800:]
        return out

    def _records(self) -> list[dict[str, Any]]:
        path = self.workdir / "rounds.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _append(self, record: dict[str, Any]) -> None:
        with open(self.workdir / "rounds.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _lessons(self) -> LessonBank | None:
        try:
            return LessonBank(self.cfg.paths.lessons_dir, self.cfg.lessons.harness_coord)
        except Exception:
            return None
