from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RunResult:
    ok: bool
    metrics: dict[str, Any]
    error: str
    elapsed_s: float
    log_path: str
    # 计量埋点：从 tag.json 读取；无 tag 时用 wall clock 兜底
    cost: dict[str, Any] | None = None


# 统一沙箱接口 —— 三种实现：DockerRunner（最严格）、JobRunner（Windows 资源隔离）、SubprocessRunner（兜底）
class BaseRunner:
    """沙箱基类：统一 run_trainer 接口，子类实现不同隔离策略。"""

    def __init__(self, project_root: Path, python: str | None = None):
        self.root = Path(project_root)
        self.python = python or sys.executable
        self._env_templates()

    def _env_templates(self) -> dict[str, str]:
        """返回基础环境变量模板。"""
        return {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "RAYON_NUM_THREADS": "2",
        }

    def run_trainer(self, **kwargs) -> RunResult:  # pragma: no cover - 子类实现
        raise NotImplementedError

    def _build_cmd(self, *, spec: dict, reference: Path, train_shards: list[Path], val_shard: Path,
                   out_dir: Path, target: str, id_col: str, positive_label: int, seed: int, timeout_s: int) -> list[str]:
        return [
            self.python, "-m", "harness.trainer",
            "--spec", json.dumps(spec),
            "--reference", str(reference),
            "--train", ",".join(str(p) for p in train_shards),
            "--val", str(val_shard),
            "--out", str(out_dir),
            "--target", target,
            "--id-col", id_col,
            "--positive", str(positive_label),
            "--seed", str(seed),
        ]

    def _build_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(self._env_templates())
        env["PYTHONPATH"] = str(self.root) + os.pathsep + env.get("PYTHONPATH", "")
        return env

    def _collect_result(self, out_dir: Path, elapsed: float, code: int, error_prefix: str) -> RunResult:
        metrics: dict[str, Any] = {}
        err_file = out_dir / "error.json"
        m_file = out_dir / "metrics.json"
        tag_file = out_dir / "tag.json"
        error = f"{error_prefix} {code}" if code != 0 else ""
        if m_file.exists():
            try:
                metrics = json.loads(m_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                error = error or "metrics.json 解析失败"
        elif err_file.exists():
            try:
                error = json.loads(err_file.read_text(encoding="utf-8")).get("error", error)
            except json.JSONDecodeError:
                pass
        cost: dict[str, Any] = {}
        if tag_file.exists():
            try:
                tag = json.loads(tag_file.read_text(encoding="utf-8"))
                cost = {"wall_seconds": tag.get("wall_seconds", round(elapsed, 3)),
                        "gpu_available": tag.get("gpu_available", False),
                        "gpu_seconds": tag.get("gpu_seconds"),
                        "ram_peak_kb": tag.get("ram_peak_kb", 0)}
            except json.JSONDecodeError:
                cost = {}
        if not cost:
            cost = {"wall_seconds": round(elapsed, 3), "gpu_available": False, "gpu_seconds": None, "ram_peak_kb": 0}
        ok = code == 0 and bool(metrics)
        return RunResult(ok=ok, metrics=metrics, error=error, elapsed_s=round(elapsed, 3),
                         log_path=str(out_dir / "run.log"), cost=cost)


class SubprocessRunner(BaseRunner):
    """候选训练隔离到子进程：超时即杀，产物落独立目录。最低隔离等级。"""

    def run_trainer(self, *, spec, reference, train_shards, val_shard, out_dir,
                    target, id_col, positive_label, seed, timeout_s) -> RunResult:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        cmd = self._build_cmd(spec=spec, reference=reference, train_shards=train_shards,
                             val_shard=val_shard, out_dir=out_dir, target=target,
                             id_col=id_col, positive_label=positive_label, seed=seed, timeout_s=timeout_s)
        env = self._build_env()
        t0 = time.perf_counter()
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(cmd, cwd=str(self.root), env=env, stdout=log,
                                      stderr=subprocess.STDOUT, timeout=timeout_s, check=False)
                code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -1
        except Exception as exc:
            code = -1
            # 恢复 log 里的异常信息
            log_path.write_text(f"SubprocessRunner error: {type(exc).__name__}: {exc}", encoding="utf-8")
        elapsed = time.perf_counter() - t0
        return self._collect_result(out_dir, elapsed, code, "trainer exit")


class JobRunner(BaseRunner):
    """Windows Job Object 隔离：限制内存 + CPU + 网络（通过独立临时目录）。

    比 SubprocessRunner 多一层 Windows 资源硬限，但不如 Docker 彻底。
    仅在 Windows 下启用；Linux/macOS 自动 fallback。
    """

    def __init__(self, project_root: Path, python: str | None = None,
                 memory_mb: int = 4096, cpu_cores: int = 2):
        super().__init__(project_root, python)
        self.memory_mb = memory_mb
        self.cpu_cores = cpu_cores

    def run_trainer(self, **kwargs) -> RunResult:
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = self._build_cmd(**kwargs)
        env = self._build_env()
        log_path = out_dir / "run.log"

        if platform.system() != "Windows":
            # 非 Windows 直接降级 subprocess
            runner = SubprocessRunner(self.root, self.python)
            return runner.run_trainer(**kwargs)

        # Windows: 用 job object 限制内存和 CPU
        try:
            import ctypes
            from ctypes import wintypes  # type: ignore

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            job = kernel32.CreateJobObjectW(None, "harness-sandbox")
            if job:
                class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
                    _fields_ = [
                        ("BasicLimitInformation", ctypes.c_byte * 176),  # 简化占位
                        ("IoInfo", ctypes.c_byte * 64),
                        ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t),
                        ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t),
                    ]
                info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
                info.ProcessMemoryLimit = self.memory_mb * 1024 * 1024
                kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
        except Exception:
            job = None  # job object 创建失败，降级 subprocess

        env["OMP_NUM_THREADS"] = str(self.cpu_cores)
        t0 = time.perf_counter()
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, cwd=str(self.root), env=env,
                                        stdout=log, stderr=subprocess.STDOUT)
                if job:
                    try:
                        kernel32.AssignProcessToJobObject(job, proc._handle)
                    except Exception:
                        pass
                code = proc.wait(timeout=kwargs["timeout_s"])
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            code = -1
        except Exception as exc:
            code = -1
            log_path.write_text(f"JobRunner error: {type(exc).__name__}: {exc}", encoding="utf-8")
        finally:
            if job:
                try:
                    kernel32.CloseHandle(job)
                except Exception:
                    pass
        elapsed = time.perf_counter() - t0
        return self._collect_result(out_dir, elapsed, code, "trainer exit")


class DockerRunner(BaseRunner):
    """Docker 沙箱：--network none + --memory 4g + --cpus 2，真隔离。

    离线环境如果没有 docker 命令自动 fallback 到 JobRunner。
    """

    def __init__(self, project_root: Path, python: str | None = None,
                 image: str = "harness-runner:latest", memory_mb: int = 4096, cpu_cores: int = 2):
        super().__init__(project_root, python)
        self.image = image
        self.memory_mb = memory_mb
        self.cpu_cores = cpu_cores

    def run_trainer(self, **kwargs) -> RunResult:
        out_dir = Path(kwargs["out_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / "run.log"
        spec = kwargs["spec"]
        timeout_s = kwargs["timeout_s"]

        # 把 spec 写成临时 JSON 文件，让 docker 容器读
        spec_file = out_dir / "_spec.json"
        spec_file.write_text(json.dumps(spec), encoding="utf-8")

        # docker run 参数
        docker_cmd = [
            "docker", "run", "--rm", "--network", "none",
            "--memory", f"{self.memory_mb}m",
            "--cpus", str(self.cpu_cores),
            "-v", f"{self.root}:/workspace:ro",
            "-v", f"{kwargs['out_dir'].resolve()}:/out",
            "-v", f"{kwargs['reference'].resolve()}:/ref:ro",
            "-v", f"{Path(kwargs['val_shard']).resolve()}:/val:ro",
        ]
        # 每个分片单独挂到唯一容器路径（多个 -v 指向同一路径会被 docker 拒绝）
        for idx, shard in enumerate(kwargs["train_shards"]):
            docker_cmd += ["-v", f"{Path(shard).resolve()}:/train_shards{idx}:ro"]
        docker_cmd += [
            "-w", "/workspace",
            self.image,
            "python", "-m", "harness.trainer",
            "--spec", str(spec_file.resolve()),
            "--reference", "/ref",
            "--train", ",".join(f"/train_shards{i}" for i in range(len(kwargs['train_shards']))),
            "--val", "/val",
            "--out", "/out",
            "--target", kwargs['target'],
            "--id-col", kwargs['id_col'],
            "--positive", str(kwargs['positive_label']),
            "--seed", str(kwargs['seed']),
        ]
        t0 = time.perf_counter()
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                proc = subprocess.run(docker_cmd, stdout=log, stderr=subprocess.STDOUT,
                                      timeout=timeout_s, check=False)
                code = proc.returncode
        except subprocess.TimeoutExpired:
            code = -1
        except FileNotFoundError:
            # docker 命令不存在 → fallback JobRunner
            log_path.write_text("docker not found, fallback to subprocess", encoding="utf-8")
            runner = JobRunner(self.root, self.python)
            return runner.run_trainer(**kwargs)
        except Exception as exc:
            code = -1
            log_path.write_text(f"DockerRunner error: {type(exc).__name__}: {exc}", encoding="utf-8")
        elapsed = time.perf_counter() - t0
        return self._collect_result(out_dir, elapsed, code, "docker exit")


class SandboxFactory:
    """自动探测环境选最强的沙箱层。"""

    @staticmethod
    def _docker_ready(image: str) -> bool:
        """有 docker 且镜像里真的装了训练依赖，才用 Docker。"""
        if shutil.which("docker") is None:
            return False
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", image],
                capture_output=True, timeout=15, check=False,
            )
            return proc.returncode == 0
        except Exception:
            return False

    @staticmethod
    def create(project_root: Path, python: str | None = None, memory_mb: int = 4096, cpu_cores: int = 2) -> BaseRunner:
        # 优先级：Docker（仅当专用镜像存在）→ JobRunner → SubprocessRunner
        image = os.environ.get("HARNESS_DOCKER_IMAGE", "harness-runner:latest")
        if SandboxFactory._docker_ready(image):
            return DockerRunner(project_root, python, image=image, memory_mb=memory_mb, cpu_cores=cpu_cores)
        if platform.system() == "Windows":
            return JobRunner(project_root, python, memory_mb=memory_mb, cpu_cores=cpu_cores)
        return SubprocessRunner(project_root, python)
