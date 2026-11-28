"""模型层自迭代：LlamaFactory（LoRA/SFT）配置与调用适配。

这里不复制 LlamaFactory 的源码（它是独立训练框架），而是把"我们的表格数据"
转成它能吃的 SFT 数据 + 生成一份可直接跑的 YAML，并在装了 CLI 时真正拉起训练。

注意：比赛主链路不依赖它（模型层自迭代是可选能力），调用失败只返回 status。
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd


def find_cli() -> list[str] | None:
    exe = shutil.which("llamafactory-cli")
    if exe:
        return [exe]
    try:
        import llamafactory  # type: ignore  # noqa: F401

        return [sys.executable, "-m", "llamafactory.cli"]
    except Exception:
        return None


def export_sft_jsonl(
    frame: pd.DataFrame,
    out_path: str | Path,
    feature_cols: list[str],
    target: str,
    instruction: str = "根据给定的传感器特征判断设备是否故障，只回答 0 或 1。",
) -> Path:
    """把一行样本变成一条 alpaca 风格 SFT 记录（特征 JSON 作 input）。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for _, row in frame.iterrows():
            payload = {c: round(float(row[c]), 6) for c in feature_cols if c in frame.columns}
            f.write(json.dumps({
                "instruction": instruction,
                "input": json.dumps(payload, ensure_ascii=False),
                "output": str(int(row[target])),
            }, ensure_ascii=False) + "\n")
    return out


def write_config(
    data_dir: str | Path,
    out_path: str | Path,
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    template: str = "qwen",
) -> Path:
    """生成 LlamaFactory 可直接执行的 SFT 配置（LoRA）。"""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        f"""### model
model_name_or_path: {base_model}
trust_remote_code: true

### method
stage: sft
do_train: true
finetuning_type: lora
lora_target: all

### dataset
dataset_dir: {Path(data_dir).as_posix()}
dataset: harness_fault
template: {template}
cutoff_len: 2048
overwrite_cache: true
preprocessing_num_workers: 2

### output
output_dir: {Path(data_dir).as_posix()}/saves/harness-lora
logging_steps: 10
save_steps: 200
plot_loss: true
overwrite_output_dir: true

### train
per_device_train_batch_size: 2
gradient_accumulation_steps: 8
learning_rate: 2.0e-4
num_train_epochs: 1.0
lr_scheduler_type: cosine
warmup_ratio: 0.05
bf16: true
""",
        encoding="utf-8",
    )
    return path


def write_dataset_info(data_dir: str | Path, file_name: str = "train.jsonl") -> Path:
    """LlamaFactory 的 dataset_info.json（声明数据集与列名映射）。"""
    path = Path(data_dir) / "dataset_info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"harness_fault": {"file_name": file_name, "columns": {
            "prompt": "instruction", "query": "input", "response": "output",
        }}}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def launch(config_path: str | Path, dry_run: bool = True, timeout: int = 3600) -> dict[str, Any]:
    cli = find_cli()
    if cli is None:
        return {"status": "config-only", "detail": "未安装 llamafactory-cli / llamafactory，已只生成配置"}
    cmd = [*cli, "train", str(config_path)]
    if dry_run:
        return {"status": "dry-run", "cmd": cmd}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"status": "ok" if proc.returncode == 0 else "failed",
                "detail": (proc.stdout or "")[-2000:] + (proc.stderr or "")[-2000:]}
    except Exception as exc:
        return {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
