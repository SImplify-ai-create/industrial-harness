"""AIDE 风格编码 agent 的工具层：受限工作区 + 命令白名单。

PROVENANCE
    upstream: WecoAI/aideml  aide/agent.py（tool 调用契约）、aide/interpreter.py（执行与超时）
    local   : upstream/aideml/aide/agent.py
    比赛镜像离线且不可信，因此这里不复用 AIDE 的整机执行器，只保留最小工具面：
    list_dir / read_file / write_file / apply_patch / run_cmd，全部锁在 workdir 内。

安全边界（硬约束）：
    - 路径一律 resolve 后必须仍在 workdir 下；
    - run_cmd 只放行 python / pytest / git 只读子命令，禁止网络与安装类命令；
    - 单文件读写有大小上限，命令有超时。
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_READ_BYTES = 512 * 1024
MAX_WRITE_BYTES = 256 * 1024
MAX_OUTPUT_CHARS = 8000
ALLOWED_EXECUTABLES = {"py", "python", "python3", "pytest"}
GIT_READONLY = {"status", "diff", "log", "show", "rev-parse"}
BLOCKED_FRAGMENTS = (
    "http://", "https://", "curl", "wget", "pip install", "pip3 install",
    "git push", "git remote", "ssh ", "scp ", "invoke-webrequest", "curl.exe",
    "rm -rf", "del /", "format ", "shutdown",
)


@dataclass
class ToolResult:
    ok: bool
    output: str

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "output": self.output}


class Workspace:
    """把所有文件与命令操作锁在 root 下的最小工具集。"""

    def __init__(self, root: str | Path, timeout_s: int = 180, max_output_chars: int = MAX_OUTPUT_CHARS):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars

    # ---------- 基础工具 ----------

    def _resolve(self, rel: str) -> Path:
        raw = str(rel or ".").replace("\\", "/")
        if raw.startswith("/") or (len(raw) > 1 and raw[1] == ":"):
            raise ValueError(f"只接受工作区内的相对路径：{rel}")
        target = (self.root / raw).resolve()
        if target != self.root and self.root not in target.parents:
            raise ValueError(f"路径越界：{rel}")
        return target

    def list_dir(self, path: str = ".") -> ToolResult:
        try:
            target = self._resolve(path)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        if not target.exists():
            return ToolResult(False, f"目录不存在：{path}")
        if not target.is_dir():
            return ToolResult(False, f"不是目录：{path}")
        rows = []
        for entry in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name))[:200]:
            tag = "dir " if entry.is_dir() else "file"
            size = "" if entry.is_dir() else f" {entry.stat().st_size}B"
            rows.append(f"{tag} {entry.relative_to(self.root).as_posix()}{size}")
        return ToolResult(True, "\n".join(rows) or "(空目录)")

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> ToolResult:
        try:
            target = self._resolve(path)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        if not target.is_file():
            return ToolResult(False, f"文件不存在：{path}")
        if target.stat().st_size > MAX_READ_BYTES:
            return ToolResult(False, f"文件超过 {MAX_READ_BYTES} 字节，请分段读取")
        try:
            text = target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return ToolResult(False, f"非 UTF-8 文本，拒绝读取：{path}")
        lines = text.splitlines()
        lo = max(1, int(start or 1))
        hi = min(len(lines), int(end)) if end else len(lines)
        body = "\n".join(f"{i:>5}\t{lines[i - 1]}" for i in range(lo, hi + 1))
        return ToolResult(True, f"# {path} (L{lo}-{hi}/{len(lines)})\n{body}")

    def write_file(self, path: str, content: str) -> ToolResult:
        if not isinstance(content, str):
            return ToolResult(False, "content 必须是字符串")
        data = content.encode("utf-8")
        if len(data) > MAX_WRITE_BYTES:
            return ToolResult(False, f"内容超过 {MAX_WRITE_BYTES} 字节，拒绝写入")
        try:
            target = self._resolve(path)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return ToolResult(True, f"已写入 {path}（{len(data)} 字节）")

    def apply_patch(self, path: str, old_string: str, new_string: str) -> ToolResult:
        if not old_string:
            return ToolResult(False, "old_string 不能为空")
        try:
            target = self._resolve(path)
        except ValueError as exc:
            return ToolResult(False, str(exc))
        if not target.is_file():
            return ToolResult(False, f"文件不存在：{path}")
        text = target.read_text(encoding="utf-8")
        count = text.count(old_string)
        if count != 1:
            return ToolResult(False, f"old_string 需唯一匹配，实际匹配 {count} 次")
        new_text = text.replace(old_string, new_string, 1)
        if len(new_text.encode("utf-8")) > MAX_WRITE_BYTES:
            return ToolResult(False, f"补丁后文件超过 {MAX_WRITE_BYTES} 字节")
        target.write_text(new_text, encoding="utf-8")
        return ToolResult(True, f"已替换 {path} 中 1 处")

    def run_cmd(self, command: str, timeout_s: int | None = None) -> ToolResult:
        try:
            argv = shlex.split(command, posix=True)
        except ValueError as exc:
            return ToolResult(False, f"命令解析失败：{exc}")
        if not argv:
            return ToolResult(False, "命令为空")

        exe = Path(argv[0]).name.lower()
        exe = {"python.exe": "python", "py.exe": "py"}.get(exe, exe)
        if exe not in ALLOWED_EXECUTABLES and exe != "git":
            return ToolResult(False, f"命令不在白名单：{argv[0]}")
        if exe == "git":
            sub = next((tok for tok in argv[1:] if not tok.startswith("-")), "")
            if sub not in GIT_READONLY:
                return ToolResult(False, f"git 只允许只读子命令：{sorted(GIT_READONLY)}")
        joined = " ".join(argv).lower()
        for bad in BLOCKED_FRAGMENTS:
            if bad in joined:
                return ToolResult(False, f"命令命中禁用片段：{bad}")

        resolved = [self._resolve_local_executable(exe)] + argv[1:]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.root) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        try:
            proc = subprocess.run(
                resolved,
                cwd=str(self.root),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=int(timeout_s or self.timeout_s),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ToolResult(False, f"命令超时（>{timeout_s or self.timeout_s}s）：{command}")
        except FileNotFoundError:
            return ToolResult(False, f"可执行文件不存在：{argv[0]}")
        except Exception as exc:  # noqa: BLE001 - 工具失败需转成观察结果，不中断 agent
            return ToolResult(False, f"{type(exc).__name__}: {exc}")

        output = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
        output = output.strip() or "(无输出)"
        if len(output) > self.max_output_chars:
            output = output[: self.max_output_chars] + "\n... (截断)"
        return ToolResult(proc.returncode == 0, f"exit={proc.returncode}\n{output}")

    @staticmethod
    def _resolve_local_executable(exe: str) -> str:
        if exe in ("py", "python", "python3"):
            return sys.executable
        found = shutil.which(exe)
        return found or exe

    def snapshot(self, path: str) -> str | None:
        """读取原始文本（不含行号），用于改动前后做 unified diff。"""
        try:
            target = self._resolve(path)
        except ValueError:
            return None
        if not target.is_file() or target.stat().st_size > MAX_READ_BYTES:
            return None
        try:
            return target.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return None

    # ---------- AIDE 式动作分发 ----------
    def apply(self, action: str, args: dict[str, Any]) -> ToolResult:
        args = args or {}
        try:
            if action == "list_dir":
                return self.list_dir(str(args.get("path") or "."))
            if action == "read_file":
                return self.read_file(
                    str(args.get("path") or ""),
                    start=int(args.get("start") or 1),
                    end=int(args["end"]) if args.get("end") else None,
                )
            if action == "write_file":
                return self.write_file(str(args.get("path") or ""), str(args.get("content") or ""))
            if action == "apply_patch":
                return self.apply_patch(
                    str(args.get("path") or ""),
                    str(args.get("old_string") or ""),
                    str(args.get("new_string") or ""),
                )
            if action == "run_cmd":
                return self.run_cmd(str(args.get("command") or ""))
        except (TypeError, ValueError) as exc:
            return ToolResult(False, f"{type(exc).__name__}: {exc}")
        return ToolResult(False, f"未知工具：{action}")


TOOL_PROMPT = """可用工具（只能调用这些，一次只调一个）：
- list_dir    {"path": "."}
- read_file   {"path": "a.py", "start": 1, "end": 200}
- write_file  {"path": "a.py", "content": "完整文件内容"}
- apply_patch {"path": "a.py", "old_string": "...", "new_string": "..."}
- run_cmd     {"command": "py -m pytest -q"}   # 仅 python/pytest/git 只读
- finish      {"summary": "本次改动的结论"}
"""


SEED_IGNORE = {
    ".git", ".dvc", ".pytest_cache", "__pycache__", ".agent", ".idea", ".vscode",
    "state", "artifacts", "data", "logs", "upstream", "node_modules", "runs",
}
MAX_SEED_FILE_BYTES = 20 * 1024 * 1024


def seed_workspace(source: str | Path, target: str | Path,
                   ignore: set[str] | None = None) -> dict[str, Any]:
    """把源目录复制成 agent 工作区（默认跳过状态/数据/大文件），省去手工准备。"""
    src = Path(source).resolve()
    dst = Path(target).resolve()
    if not src.is_dir():
        raise ValueError(f"源目录不存在：{src}")
    if dst == src or src in dst.parents or dst in src.parents:
        raise ValueError("工作区不能与源目录相同或互相包含")
    blocked = set(ignore or SEED_IGNORE)
    dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped: list[str] = []

    def _ignore(directory: str, names: list[str]) -> list[str]:
        return [name for name in names if name in blocked]

    for item in sorted(src.iterdir(), key=lambda p: p.name):
        if item.name in blocked:
            continue
        dest = dst / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True, ignore=_ignore)
            copied += sum(1 for path in dest.rglob("*") if path.is_file())
            continue
        if item.stat().st_size > MAX_SEED_FILE_BYTES:
            skipped.append(item.name)
            continue
        shutil.copy2(item, dest)
        copied += 1
    return {"source": str(src), "workdir": str(dst), "files": copied, "skipped_large": skipped}

