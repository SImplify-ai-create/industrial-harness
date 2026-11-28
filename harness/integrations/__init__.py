"""第三方能力适配层：装了就用真库，没装就给出明确降级状态。"""

from __future__ import annotations

import importlib
from typing import Any

BACKENDS = {
    "evidently": "漂移报告（DataDriftPreset）",
    "nannyml": "无标签性能估计（CBPE）",
    "alibi_detect": "MMD 统计检验",
    "mlflow": "实验记录 + 模型注册表 + 别名回滚",
    "langfuse": "trace / token 计量",
    "inspect_ai": "标准化 eval（Task/Solver/Scorer）",
    "dvc": "数据与流水线版本",
    "llamafactory": "LoRA/SFT 模型层自迭代",
    "pytrio": "PyTRIO 官方千问采样 + LoRA 微调（比赛唯一允许）",
}


def status() -> dict[str, Any]:
    """逐项探测，返回 {name: {available, version, note}}。"""
    out: dict[str, Any] = {}
    for name, note in BACKENDS.items():
        try:
            mod = importlib.import_module(name)
            out[name] = {"available": True, "version": getattr(mod, "__version__", "?"), "note": note}
        except Exception:
            out[name] = {"available": False, "version": None, "note": note}
    return out


def summary_text() -> str:
    rows = ["| 能力 | 状态 | 说明 |", "|---|---|---|"]
    for name, info in status().items():
        rows.append(f"| {name} | {'OK ' + str(info['version']) if info['available'] else '未安装（降级）'} | {info['note']} |")
    return "\n".join(rows)


__all__ = [
    "status",
    "summary_text",
    "drift_backends",
    "tracking",
    "repro",
    "finetune",
    "pytrio_sft",
    "bench",
]
