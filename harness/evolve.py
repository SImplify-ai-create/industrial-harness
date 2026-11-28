"""OpenEvolve 的 MAP-Elites + 岛屿种群移植，用于策略层搜索（受控自改进）。

PROVENANCE
    upstream: algorithmicsuperintelligence/OpenEvolve
      openevolve/database.py     Program / ProgramDatabase（MAP-Elites、岛屿、archive、迁移）
      openevolve/population.py   种群快照与策略钩子的形状
      openevolve/utils/metrics_utils.py  get_fitness_score（按 fitness 而非单一指标比较）
    local: upstream/openevolve/openevolve/*
    做法：不 import 上游包，把"每岛一张特征网格 + 精英 archive + 探索/利用/随机
    三路父代采样 + 周期性迁移"重写为可复现的本地实现。被进化的"程序"是
    harness 的策略 JSON（只在 cfg.policy_mutable 白名单内变异）。

为什么不用 AIDE/OpenEvolve 原样跑代码：比赛镜像是只读的 /app 且离线，
上游包没有安装；而策略层的可进化对象本来就是白名单参数，重写这层算法
比拉一个需要 LLM+沙箱的完整框架更可控，也保留了上游的选择语义。
"""

from __future__ import annotations

import hashlib
import json
import random
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .policy import CATEGORICAL, DEFAULT_POLICY, RANGES


@dataclass
class Program:
    """一次被评估过的策略。code = 策略 JSON（规范化后），metrics 至少含 score。"""

    code: str
    metrics: dict[str, float] = field(default_factory=dict)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    parent_id: str | None = None
    generation: int = 0
    island: int = 0
    timestamp: float = field(default_factory=time.time)
    changes: str = ""

    @property
    def policy(self) -> dict[str, Any]:
        return json.loads(self.code)

    @property
    def score(self) -> float:
        return float(self.metrics.get("score", float("-inf")))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict[str, Any]) -> "Program":
        return cls(**{k: row[k] for k in row if k in cls.__dataclass_fields__})


def _canon(policy: dict[str, Any]) -> str:
    return json.dumps(policy, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


class EvolutionDB:
    """MAP-Elites × 岛屿种群。特征维度默认 (score, complexity)。"""

    def __init__(
        self,
        num_islands: int = 3,
        feature_dims: tuple[str, ...] = ("score", "complexity"),
        bins: int = 5,
        archive_size: int = 12,
        exploration_ratio: float = 0.5,
        exploitation_ratio: float = 0.3,
        migration_interval: int = 4,
        seed: int = 7,
    ):
        self.num_islands = max(1, num_islands)
        self.feature_dims = tuple(feature_dims)
        self.bins = max(2, bins)
        self.archive_size = max(self.num_islands, archive_size)
        self.exploration_ratio = exploration_ratio
        self.exploitation_ratio = exploitation_ratio
        self.migration_interval = max(1, migration_interval)
        self.rng = random.Random(seed)

        self.programs: dict[str, Program] = {}
        self.islands: list[set[str]] = [set() for _ in range(self.num_islands)]
        self.feature_maps: list[dict[str, str]] = [{} for _ in range(self.num_islands)]
        self.archive: set[str] = set()
        self.best_id: str | None = None
        self.generations: list[int] = [0] * self.num_islands
        self.current_island = 0
        self.last_migration = 0
        self._stats: dict[str, tuple[float, float]] = {d: (float("inf"), float("-inf")) for d in self.feature_dims}
        self._code_hash: dict[str, str] = {}

    # ---------- 特征 ----------

    def _feature_value(self, program: Program, dim: str) -> float:
        if dim == "complexity":
            # 与上游"代码长度"同构：这里用规范化 JSON 里非默认参数的量做复杂度
            try:
                policy = program.policy
            except json.JSONDecodeError:
                return float(len(program.code))
            return float(sum(
                1 for k, v in policy.items()
                if DEFAULT_POLICY.get(k, object()) != v
            ))
        value = program.metrics.get(dim)
        return float(value) if isinstance(value, (int, float)) else 0.0

    def _coords(self, program: Program) -> list[int]:
        coords = []
        for dim in self.feature_dims:
            value = self._feature_value(program, dim)
            lo, hi = self._stats[dim]
            lo, hi = min(lo, value), max(hi, value)
            self._stats[dim] = (lo, hi)
            span = hi - lo
            scaled = 0.5 if span <= 1e-12 else (value - lo) / span
            coords.append(max(0, min(self.bins - 1, int(scaled * self.bins))))
        return coords

    @staticmethod
    def _key(coords: list[int]) -> str:
        return "-".join(str(c) for c in coords)

    def _is_better(self, a: Program, b: Program) -> bool:
        if not a.metrics and not b.metrics:
            return a.timestamp > b.timestamp
        if a.metrics and not b.metrics:
            return True
        if b.metrics and not a.metrics:
            return False
        return a.score > b.score

    # ---------- 写入 ----------

    def add(self, program: Program, target_island: int | None = None) -> bool:
        """插入一个策略。返回 False 表示被新颖性过滤拦下。"""
        if target_island is None:
            parent = self.programs.get(program.parent_id or "")
            island = int(parent.island) if parent else self.current_island
        else:
            island = target_island
        island %= self.num_islands
        program.island = island

        # 新颖性：同岛内 code 完全相同直接拒（上游还有 embedding/LLM 判定，这里用规范化哈希等价替代）
        digest = hashlib.sha256(program.code.encode()).hexdigest()
        if any(
            pid in self.programs and hashlib.sha256(self.programs[pid].code.encode()).hexdigest() == digest
            for pid in self.islands[island]
        ):
            return False

        self.programs[program.id] = program
        self.islands[island].add(program.id)

        coords = self._coords(program)
        key = self._key(coords)
        cell = self.feature_maps[island]
        incumbent = self.programs.get(cell.get(key, ""))
        if incumbent is None or self._is_better(program, incumbent):
            cell[key] = program.id

        self._update_archive(program)
        if self.best_id is None or self._is_better(program, self.programs.get(self.best_id, program)):
            self.best_id = program.id
        self.generations[island] += 1
        self._maybe_migrate()
        return True

    def _update_archive(self, program: Program) -> None:
        if len(self.archive) < self.archive_size:
            self.archive.add(program.id)
            return
        worst = min((self.programs[pid] for pid in self.archive if pid in self.programs),
                    key=lambda p: p.score, default=None)
        if worst is not None and self._is_better(program, worst):
            self.archive.discard(worst.id)
            self.archive.add(program.id)

    def _maybe_migrate(self) -> None:
        generation = min(self.generations)
        if generation - self.last_migration < self.migration_interval:
            return
        self.last_migration = generation
        for i in range(self.num_islands):
            members = [self.programs[pid] for pid in self.islands[i] if pid in self.programs]
            if not members:
                continue
            elite = max(members, key=lambda p: p.score)
            target = (i + 1) % self.num_islands
            if elite.id in self.islands[target]:
                continue
            migrant = Program(
                code=elite.code,
                metrics=dict(elite.metrics),
                parent_id=elite.id,
                generation=elite.generation,
                island=target,
                changes=f"migrant from island {i}",
            )
            self.programs[migrant.id] = migrant
            self.islands[target].add(migrant.id)
            key = self._key(self._coords(migrant))
            self.feature_maps[target].setdefault(key, migrant.id)

    # ---------- 采样 ----------

    def sample_parent(self) -> Program | None:
        if not self.programs:
            return None
        draw = self.rng.random()
        if draw < self.exploration_ratio:
            return self._sample_from_island(self.current_island, weighted=True)
        if draw < self.exploration_ratio + self.exploitation_ratio:
            return self._sample_archive()
        return self.programs[self.rng.choice(list(self.programs))]

    def _sample_from_island(self, island: int, weighted: bool = False) -> Program | None:
        members = [self.programs[pid] for pid in self.islands[island] if pid in self.programs]
        if not members:
            members = list(self.programs.values())
        if not members:
            return None
        if not weighted:
            return self.rng.choice(members)
        weights = []
        for p in members:
            base = p.score if p.score != float("-inf") else 0.0
            weights.append(max(base, 1e-6))
        total = sum(weights)
        r = self.rng.random() * total
        acc = 0.0
        for p, w in zip(members, weights):
            acc += w
            if acc >= r:
                return p
        return members[-1]

    def _sample_archive(self) -> Program | None:
        members = [self.programs[pid] for pid in self.archive if pid in self.programs]
        if not members:
            return self._sample_from_island(self.current_island)
        return self.rng.choice(members)

    def next_island(self) -> int:
        self.current_island = (self.current_island + 1) % self.num_islands
        return self.current_island

    # ---------- 查询 ----------

    def best(self) -> Program | None:
        return self.programs.get(self.best_id or "")

    def top(self, k: int = 5) -> list[Program]:
        return sorted(self.programs.values(), key=lambda p: p.score, reverse=True)[:k]

    def stats(self) -> dict[str, Any]:
        return {
            "programs": len(self.programs),
            "islands": [len(i) for i in self.islands],
            "cells": [len(m) for m in self.feature_maps],
            "archive": len(self.archive),
            "best": self.best_id,
            "best_score": (self.best().score if self.best() else None),
            "generations": list(self.generations),
        }

    # ---------- 持久化 ----------

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "config": {
                        "num_islands": self.num_islands,
                        "feature_dims": list(self.feature_dims),
                        "bins": self.bins,
                        "archive_size": self.archive_size,
                        "exploration_ratio": self.exploration_ratio,
                        "exploitation_ratio": self.exploitation_ratio,
                        "migration_interval": self.migration_interval,
                    },
                    "programs": [p.to_dict() for p in self.programs.values()],
                    "islands": [sorted(i) for i in self.islands],
                    "feature_maps": self.feature_maps,
                    "archive": sorted(self.archive),
                    "best_id": self.best_id,
                    "generations": self.generations,
                    "current_island": self.current_island,
                    "last_migration": self.last_migration,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return p

    @classmethod
    def load(cls, path: str | Path) -> "EvolutionDB":
        p = Path(path)
        if not p.exists():
            return cls()
        raw = json.loads(p.read_text(encoding="utf-8"))
        cfg = raw.get("config", {})
        db = cls(
            num_islands=int(cfg.get("num_islands", 3)),
            feature_dims=tuple(cfg.get("feature_dims", ["score", "complexity"])),
            bins=int(cfg.get("bins", 5)),
            archive_size=int(cfg.get("archive_size", 12)),
            exploration_ratio=float(cfg.get("exploration_ratio", 0.5)),
            exploitation_ratio=float(cfg.get("exploitation_ratio", 0.3)),
            migration_interval=int(cfg.get("migration_interval", 4)),
        )
        for row in raw.get("programs", []):
            prog = Program.from_dict(row)
            db.programs[prog.id] = prog
        db.islands = [set(i) for i in raw.get("islands", [[] for _ in range(db.num_islands)])]
        db.feature_maps = raw.get("feature_maps", [{} for _ in range(db.num_islands)])
        db.archive = set(raw.get("archive", []))
        db.best_id = raw.get("best_id")
        db.generations = raw.get("generations", [0] * db.num_islands)
        db.current_island = int(raw.get("current_island", 0))
        db.last_migration = int(raw.get("last_migration", 0))
        for prog in db.programs.values():
            for dim in db.feature_dims:
                v = db._feature_value(prog, dim)
                lo, hi = db._stats[dim]
                db._stats[dim] = (min(lo, v), max(hi, v))
        return db


class PolicyEvolver:
    """把策略层接到岛屿种群上：父代采样 → 白名单内变异 → 归档 → 迁移。"""

    def __init__(self, mutable: list[str], state_path: str | Path, seed: int = 7, **db_kwargs: Any):
        self.mutable = set(mutable)
        self.path = Path(state_path)
        self.db = EvolutionDB.load(self.path) if self.path.exists() else EvolutionDB(seed=seed, **db_kwargs)

    def propose(self, current: dict[str, Any], rng: Any | None = None) -> tuple[dict[str, Any], str, Any, Any, str | None]:
        """返回 (新策略, 变更字段, 旧值, 新值, 父代 id)；沿用上游三路父代采样的祖先。"""
        parent = self.db.sample_parent()
        base = dict(parent.policy) if parent is not None else dict(current)
        keys = [k for k in sorted(RANGES) if k in self.mutable] + [k for k in sorted(CATEGORICAL) if k in self.mutable]
        if not keys:
            return base, "", None, None, (parent.id if parent else None)
        r = rng if rng is not None else self.db.rng
        # 上游是"逐代小幅变异"，这里一次改 1~2 个 knob，保证可归因
        n_changes = 1 if len(self.db.programs) < 4 else int(r.integers(1, 3)) if hasattr(r, "integers") else self.db.rng.randint(1, 2)
        changed: list[str] = []
        old_val = new_val = None
        used: set[str] = set()
        for _ in range(max(1, n_changes)):
            pool = [k for k in keys if k not in used] or keys
            key = pool[int(r.integers(0, len(pool)))] if hasattr(r, "integers") else self.db.rng.choice(pool)
            used.add(key)
            old = base.get(key, DEFAULT_POLICY.get(key))
            if key in CATEGORICAL:
                options = [v for v in CATEGORICAL[key] if v != old] or [old]
                new = (options[int(r.integers(0, len(options)))] if hasattr(r, "integers") else self.db.rng.choice(options))
            else:
                lo, hi = RANGES[key]
                span = hi - lo
                direction = 1.0 if (r.random() < 0.5) else -1.0
                step = float(r.uniform(0.1, 0.35)) if hasattr(r, "uniform") else self.db.rng.uniform(0.1, 0.35)
                new = max(lo, min(hi, float(old) + direction * span * step))
                if new == old:  # 撞到下界/上界：换方向再试，避免白白浪费一代
                    new = max(lo, min(hi, float(old) - direction * span * step))
                if key == "train_window":
                    new = float(int(round(new)))
            if new != old:
                base[key] = new
                changed.append(key)
                old_val, new_val = old, new
        field_desc = "+".join(changed) or "noop"
        return base, field_desc, old_val, new_val, (parent.id if parent else None)

    def record(self, policy: dict[str, Any], utility: float, cost: float = 0.0, parent_id: str | None = None, changes: str = "") -> Program:
        clean = {k: v for k, v in policy.items() if not k.startswith("_")}
        complexity = sum(1 for k in RANGES if abs(float(clean.get(k, DEFAULT_POLICY.get(k, 0))) - float(DEFAULT_POLICY.get(k, 0))) > 1e-9)
        program = Program(
            code=_canon(clean),
            metrics={"score": float(utility), "cost": float(cost), "complexity": float(complexity)},
            parent_id=parent_id,
            changes=changes,
        )
        if program.parent_id is None:
            # 无父代的新策略轮转落岛，避免冷启动时全塞进 0 号岛
            self.db.current_island = self.db.next_island()
        self.db.add(program)
        self.db.save(self.path)
        return program

    def stats(self) -> dict[str, Any]:
        return self.db.stats()
