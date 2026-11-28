from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_POLICY: dict[str, Any] = {
    "explore_ratio": 0.25,
    "feature_frac": 1.0,
    "recency_weight": 1.0,
    "drift_sensitivity": 1.0,
    "train_window": 3,
    "prompt_style": "concise",
}

RANGES: dict[str, tuple[float, float]] = {
    "explore_ratio": (0.10, 0.50),
    "feature_frac": (0.60, 1.00),
    "recency_weight": (0.30, 1.00),
    "drift_sensitivity": (0.60, 1.60),
    "train_window": (1.0, 4.0),
}
CATEGORICAL = {"prompt_style": ["concise", "detailed"]}


class PolicyEngine:
    """策略层（受控 RSI）：只改白名单参数，一次一个变量，A/B 两周期后决定采纳或回退。

    任何越界或未授权字段都会被拒绝；策略变更全过程写入实验记录。
    """

    def __init__(self, cfg, state_path: Path):
        self.cfg = cfg
        self.path = Path(state_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mutable = set(cfg.policy_mutable)
        self.state = self._load()
        # 策略层搜索后端：OpenEvolve 的岛屿种群（MAP-Elites），失败则退回单点变异
        self.evolver = None
        evolve_cfg = getattr(cfg, "evolve", None)
        if evolve_cfg is not None and getattr(evolve_cfg, "enabled", False):
            try:
                from .evolve import PolicyEvolver

                self.evolver = PolicyEvolver(
                    mutable=sorted(self.mutable),
                    state_path=cfg.paths.evolve_path,
                    seed=cfg.loop.seed,
                    num_islands=evolve_cfg.num_islands,
                    bins=evolve_cfg.bins,
                    archive_size=evolve_cfg.archive_size,
                    exploration_ratio=evolve_cfg.exploration_ratio,
                    exploitation_ratio=evolve_cfg.exploitation_ratio,
                    migration_interval=evolve_cfg.migration_interval,
                )
            except Exception:
                self.evolver = None

    def _load(self) -> dict[str, Any]:
        if self.path.exists():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {"current": dict(DEFAULT_POLICY), "pending": None, "history": []}

    def _save(self) -> None:
        self.path.write_text(json.dumps(self.state, ensure_ascii=False, indent=2), encoding="utf-8")

    def active(self) -> dict[str, Any]:
        pending = self.state.get("pending")
        return dict(pending["policy"]) if pending else dict(self.state["current"])

    def mutate(self, rng: np.random.Generator) -> tuple[dict[str, Any], str, Any, Any]:
        base = dict(self.active())
        keys = sorted(k for k in RANGES if k in self.mutable) + sorted(k for k in CATEGORICAL if k in self.mutable)
        if not keys:
            return base, "", None, None
        key = keys[int(rng.integers(0, len(keys)))]
        old = base[key]
        if key in CATEGORICAL:
            options = [v for v in CATEGORICAL[key] if v != old]
            new = options[int(rng.integers(0, len(options)))] if options else old
            if new == old:
                return base, key, old, old
        else:
            lo, hi = RANGES[key]
            span = hi - lo
            direction = 1.0 if rng.random() < 0.5 else -1.0
            new = float(np.clip(float(old) + direction * span * float(rng.uniform(0.1, 0.35)), lo, hi))
            if key == "train_window":
                new = float(int(round(new)))
            if abs(new - float(old)) < 1e-9:
                new = float(lo if old == hi else hi)
        base[key] = new
        return base, key, old, new

    def maybe_propose(self, records: list[dict], cycle: int, eps: float) -> dict[str, Any] | None:
        """待定策略满两个周期后结算；否则按周期提出新变异。返回本次变更描述。"""
        pending = self.state.get("pending")
        if pending and cycle - int(pending["start_cycle"]) >= 2:
            recent = self._utilities(records, after_cycle=int(pending["start_cycle"]))
            baseline = float(pending["baseline"])
            if recent and np.mean(recent) > baseline * (1.0 + eps):
                self.state["current"] = dict(pending["policy"])
                verdict = "adopt"
                reason = f"策略 A/B：均值效用 {np.mean(recent):.5f} > 基线 {baseline:.5f}"
            else:
                verdict = "revert"
                cur = np.mean(recent) if recent else 0.0
                reason = f"策略 A/B：均值效用 {cur:.5f} 未超过基线 {baseline:.5f}"
            self.state["pending"] = None
            self.state["history"].append(
                {"cycle": cycle, "action": verdict, "field": pending["field"], "from": pending["old"], "to": pending["new"], "reason": reason, "ts": time.time()}
            )
            self._save()
            if self.evolver is not None:
                try:
                    self.evolver.record(
                        pending["policy"],
                        utility=float(np.mean(recent)) if recent else 0.0,
                        cost=abs(float(pending["new"]) - float(pending["old"])) if isinstance(pending["new"], (int, float)) else 0.0,
                        parent_id=pending.get("parent_id"),
                        changes=pending["field"],
                    )
                except Exception:
                    pass
            return {"action": verdict, "field": pending["field"], "old": pending["old"], "new": pending["new"], "reason": reason}

        if not pending and cycle % max(1, self.cfg.loop.policy_every_n_cycles) == 0:
            rng = np.random.default_rng(self.cfg.loop.seed + cycle)
            parent_id = None
            if self.evolver is not None:
                policy, key, old, new, parent_id = self.evolver.propose(self.active(), rng)
            else:
                policy, key, old, new = self.mutate(rng)
            if not key or key == "noop":
                return None
            fields = key.split("+")
            if any(f not in self.mutable for f in fields):
                return None
            baseline_list = self._utilities(records, last_n=4)
            baseline = float(np.mean(baseline_list)) if baseline_list else 0.0
            self.state["pending"] = {
                "policy": policy,
                "field": key,
                "old": old,
                "new": new,
                "baseline": baseline,
                "start_cycle": cycle,
                "parent_id": parent_id,
            }
            self._save()
            return {"action": "propose", "field": key, "old": old, "new": new, "baseline": round(baseline, 6)}
        return None

    @staticmethod
    def _utilities(records: list[dict], after_cycle: int = -10**9, last_n: int = 0) -> list[float]:
        vals = [
            float(r["utility"])
            for r in records
            if r.get("stage") == "experiment" and r.get("utility") is not None and int(r.get("cycle", 0)) > after_cycle
        ]
        return vals[-last_n:] if last_n else vals
