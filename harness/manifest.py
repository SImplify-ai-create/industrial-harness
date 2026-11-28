"""受控 RSI 不可变边界：核心编排文件 hash 锁。

policy 层（search / diagnose / llm / trainer）只能变异白名单超参和策略代码，
但不能修改"编排核心"（loop / gate / registry / budget / sandbox / search / manifest）。
这些文件的 SHA256 写在 CORE_MANIFEST.json 里，Harness 启动时强制校验。

如果核心文件确实需要改（例如 harness 开发者手动调优），请运行：
    python -m harness.cli init-manifest
重新生成 manifest。策略层没有这个能力 —— 这是硬边界。
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ===== 核心不可变文件：policy 层变异时不能触碰 =====
# 路径相对 PROJECT_ROOT（即 harness 项目根目录）
CORE_FILES: list[str] = [
    "harness/loop.py",           # 主循环编排
    "harness/gate.py",           # 闸门判定
    "harness/registry.py",       # alias 切换 / 回滚硬门禁
    "harness/budget.py",         # 预算账本
    "harness/sandbox.py",        # 训练隔离
    "harness/search.py",         # 搜索引擎（Optuna 目标可以变但文件本身不可变）
    "harness/manifest.py",       # 本模块自己也锁住，防止 policy 层绕过签名
    "harness/config.py",         # 配置加载与 policy_mutable 白名单 —— 边界定义者
    "harness/evolve.py",         # OpenEvolve 策略层搜索（岛屿种群）
    "harness/lesson_bank.py",    # Kapso 经验库（置信度不可被策略层伪造）
    "harness/solution_tree.py",  # AIDE 方案树（诊断归因）
    # 检测器注册表与实现不允许策略层改写
    "harness/detectors/__init__.py",
    "harness/detectors/registry.py",
    "harness/detectors/kernels.py",
]

MANIFEST_PATH = PROJECT_ROOT / "CORE_MANIFEST.json"


class BoundaryViolationError(RuntimeError):
    """核心编排文件被 policy 层篡改。"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _absolute_paths() -> list[Path]:
    return [PROJECT_ROOT / name for name in CORE_FILES]


def compute_manifest() -> dict[str, Any]:
    """扫描核心文件并生成 manifest dict。

    键用相对仓库根的路径（如 ``harness/detectors/registry.py``）而非裸文件名：
    核心清单里已有同名文件（registry.py / __init__.py），裸名会互相覆盖。
    """
    entries: dict[str, str] = {}
    for p in _absolute_paths():
        key = p.relative_to(PROJECT_ROOT).as_posix()
        if not p.exists():
            entries[key] = "MISSING"
            continue
        entries[key] = _sha256_file(p)
    return {
        "version": 1,
        "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S"),
        "files": entries,
    }


def write_manifest() -> Path:
    """写 manifest 到磁盘，返回路径。"""
    manifest = compute_manifest()
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return MANIFEST_PATH


def load_manifest() -> dict[str, Any] | None:
    if not MANIFEST_PATH.exists():
        return None
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def verify_manifest() -> None:
    """启动时校验核心文件是否与 manifest 匹配。不匹配则抛 BoundaryViolationError。"""
    manifest = load_manifest()
    if manifest is None:
        # 首次运行自动生成，不报错 —— 之后就有了
        write_manifest()
        return
    expected = manifest.get("files", {})
    current = compute_manifest()["files"]
    violations: list[str] = []
    for name in sorted(set(expected) | set(current)):
        exp_hash = expected.get(name, "MISSING")
        cur_hash = current.get(name, "MISSING")
        if exp_hash != cur_hash:
            violations.append(f"  {name}: expected {exp_hash[:12]}... got {cur_hash[:12]}...")
    if violations:
        msg = (
            "受控 RSI 边界被突破 —— 以下核心编排文件在本轮被 policy 层修改：\n"
            + "\n".join(violations)
            + "\n\n这是硬边界违规，拒绝启动。"
            + "如确为开发者手动修改，请运行 `python -m harness.cli init-manifest` 重新签名。"
        )
        raise BoundaryViolationError(msg)
