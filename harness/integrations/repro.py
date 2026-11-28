"""数据/实验版本：DVC 集成（保证任何一次实验都能复现、能回滚）。

已有 CORE_MANIFEST 锁编排代码、registry alias 回滚模型；DVC 补的是**数据与流水线**
这一层：reference/stream 分片、产出 artifact、整条 dvc.yaml 阶段。

全部通过 `python -m dvc` 子进程调用，命令找不到时返回明确 status（不抛）。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

DVC_YAML = """stages:
  init_data:
    cmd: python -m harness init-data
    deps:
      - harness/data.py
    outs:
      - data/reference.csv
      - data/stream_01.csv
      - data/stream_02.csv
      - data/stream_03.csv
      - data/stream_04.csv
      - data/stream_05.csv
"""


def _run(args: list[str], cwd: Path, timeout: int = 300) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "dvc", *args],
            cwd=str(cwd), capture_output=True, text=True, timeout=timeout,
        )
        return proc.returncode, (proc.stdout or "") + (proc.stderr or "")
    except Exception as exc:
        return -1, f"{type(exc).__name__}: {exc}"


def dvc_version() -> str | None:
    code, out = _run(["--version"], Path.cwd(), timeout=60)
    return out.strip().splitlines()[-1] if code == 0 else None


def ensure_repo(root: str | Path) -> dict[str, Any]:
    """在工程根下 dvc init（幂等）。git 后端被策略拦截时退到 --no-scm。"""
    root = Path(root)
    if (root / ".dvc").is_dir():
        return {"status": "already-initialized", "root": str(root)}
    code, out = _run(["init"], root, timeout=120)
    if code != 0:
        # 典型原因：pygit2 的 _libgit2.dll 被本机应用控制策略阻止
        code2, out2 = _run(["init", "--no-scm"], root, timeout=120)
        if code2 == 0:
            return {"status": "ok", "mode": "no-scm", "detail": "git 后端不可用，已用 --no-scm 初始化"}
        return {"status": "failed", "detail": (out + out2)[-800:]}
    return {"status": "ok", "mode": "git"}


def track(paths: list[str | Path], root: str | Path) -> dict[str, Any]:
    root = Path(root)
    out: list[dict[str, Any]] = []
    for p in paths:
        target = Path(p)
        rel = target.resolve().relative_to(root.resolve()) if target.is_absolute() else target
        if not (root / rel).exists():
            out.append({"path": str(rel), "status": "missing"})
            continue
        code, text = _run(["add", str(rel)], root)
        if code != 0 and "overlaps with an output of stage" in text:
            # 已是 dvc.yaml 某阶段的输出：用 commit 记录哈希，而不是重复 add
            code, text = _run(["commit", "-f", str(rel)], root)
        out.append({"path": str(rel), "status": "ok" if code == 0 else "failed", "detail": text[-400:]})
    return {"tracked": out}


def write_pipeline(root: str | Path) -> Path:
    root = Path(root)
    path = root / "dvc.yaml"
    path.write_text(DVC_YAML, encoding="utf-8")
    return path


def reproduce(root: str | Path, stage: str | None = None) -> dict[str, Any]:
    args = ["repro"] + ([stage] if stage else [])
    code, out = _run(args, Path(root), timeout=1800)
    return {"status": "ok" if code == 0 else "failed", "detail": out[-2000:]}


def status(root: str | Path) -> dict[str, Any]:
    root = Path(root)
    code, out = _run(["status", "--json"], root, timeout=120)
    if code != 0:
        return {"status": "unavailable", "detail": out[-400:]}
    try:
        return {"status": "ok", "data": json.loads(out or "{}")}
    except json.JSONDecodeError:
        return {"status": "ok", "raw": out[-800:]}
