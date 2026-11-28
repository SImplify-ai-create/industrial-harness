"""实验观测：Langfuse（trace/token）+ inspect_ai（标准化 eval）。

MLflow 已在 harness/registry.py + records.py 里接了（模型注册表别名回滚 + 逐次实验），
这里补上另两块：
- Langfuse：把每个闭环阶段当作一个 span，记 token/延迟/决策，主观分"实验规范"吃这个；
- inspect_ai：把漂移判据变成可归档、可复现的标准化 eval（Task/Solver/Scorer）。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


# ------------------------------------------------------------------- Langfuse

class Tracer:
    """Langfuse 的薄封装。没配 key 或没装库时退化为 no-op，不影响主闭环。"""

    def __init__(self, enabled: bool = False):
        self.client = None
        if not enabled:
            return
        try:
            from langfuse import Langfuse  # type: ignore

            if os.environ.get("LANGFUSE_PUBLIC_KEY"):
                self.client = Langfuse()
        except Exception:
            self.client = None

    @property
    def available(self) -> bool:
        return self.client is not None

    def span(self, name: str, **metadata: Any) -> "TracerSpan":
        return TracerSpan(self, name, metadata)

    def flush(self) -> None:
        if self.client is not None:
            try:
                self.client.flush()
            except Exception:
                pass


class TracerSpan:
    def __init__(self, tracer: Tracer, name: str, metadata: dict[str, Any]):
        self.tracer = tracer
        self.name = name
        self.metadata = metadata
        self._ctx = None
        self._span = None

    def __enter__(self) -> "TracerSpan":
        client = self.tracer.client
        if client is None:
            return self
        try:
            if hasattr(client, "start_as_current_span"):  # langfuse v3
                self._ctx = client.start_as_current_span(name=self.name)
                self._span = self._ctx.__enter__()
            else:  # langfuse v2
                self._span = client.trace(name=self.name)
        except Exception:
            self._span = None
        return self

    def update(self, **fields: Any) -> None:
        if self._span is None:
            return
        try:
            if hasattr(self._span, "update"):
                self._span.update(metadata={**self.metadata, **fields})
            elif hasattr(self._span, "update_trace"):
                self._span.update_trace(metadata={**self.metadata, **fields})
        except Exception:
            pass

    def __exit__(self, *exc: Any) -> None:
        if self._ctx is not None:
            try:
                self._ctx.__exit__(*exc)
            except Exception:
                pass


# ----------------------------------------------------------------- inspect_ai

def _case_severity(ref: np.ndarray, cur: np.ndarray) -> str:
    """与 harness.drift 同口径的轻量判据，供 eval 的 solver 使用。"""
    from scipy import stats

    from ..drift import population_stability_index

    psi = population_stability_index(ref, cur)
    try:
        p = float(stats.ks_2samp(ref, cur, method="asymp").pvalue)
    except Exception:
        p = 1.0
    if psi >= 0.25 or p < 0.01:
        return "critical"
    if psi >= 0.10 or p < 0.05:
        return "warning"
    return "none"


def build_drift_task(cases: list[dict[str, Any]] | None = None, seed: int = 7):
    """构造一个可归档的 inspect_ai Task：输入两段分布，输出漂移等级。"""
    from inspect_ai import Task  # type: ignore
    from inspect_ai.dataset import MemoryDataset, Sample  # type: ignore
    from inspect_ai.scorer import Score, Target, accuracy, scorer  # type: ignore
    from inspect_ai.solver import TaskState, solver  # type: ignore

    if cases is None:
        rng = np.random.default_rng(seed)
        cases = []
        for shift, label in ((0.0, "none"), (0.6, "warning"), (2.2, "critical")):
            cases.append({
                "ref": rng.normal(0, 1, 400).tolist(),
                "cur": rng.normal(shift, 1.4 if shift else 1.0, 400).tolist(),
                "label": label,
            })

    dataset = MemoryDataset(
        samples=[
            Sample(id=str(i), input=__import__("json").dumps({"ref": c["ref"], "cur": c["cur"]}), target=c["label"])
            for i, c in enumerate(cases)
        ]
    )

    @solver
    def detector():
        async def solve(state: TaskState, generate) -> TaskState:  # noqa: ANN001
            payload = __import__("json").loads(state.input) if isinstance(state.input, str) else {}
            severity = _case_severity(np.asarray(payload["ref"]), np.asarray(payload["cur"]))
            state.output.completion = severity
            return state

        return solve

    @scorer(metrics=[accuracy()])
    def severity_match():
        async def score(state: TaskState, target: Target) -> Score:  # noqa: ANN001
            return Score(value=1.0 if state.output.completion == target.text else 0.0,
                         answer=state.output.completion)
        return score

    return Task(dataset=dataset, solver=detector(), scorer=severity_match(), name="harness-drift-eval")


def run_inspect_eval(out_dir: str | Path | None = None) -> dict[str, Any]:
    """真正调用 inspect_ai.eval（离线 mockllm，不需要 API key），结果可归档。"""
    try:
        from inspect_ai import eval as inspect_eval  # type: ignore

        task = build_drift_task()
        logs = inspect_eval(task, model="mockllm/model", display="none")
        log = logs[0]
        results = getattr(log, "results", None)
        scores: dict[str, Any] = {}
        if results is not None and getattr(results, "scores", None):
            for name, score in results.scores[0].metrics.items():
                scores[name] = getattr(score, "value", None)
        path = None
        if out_dir is not None:
            out = Path(out_dir)
            out.mkdir(parents=True, exist_ok=True)
            path = out / "inspect_eval.json"
            path.write_text(
                __import__("json").dumps({"status": str(getattr(log, "status", "")), "scores": scores},
                                         ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return {"status": "ok", "scores": scores, "log": str(path) if path else None}
    except Exception as exc:
        return {"status": f"unavailable: {type(exc).__name__}: {exc}"}
