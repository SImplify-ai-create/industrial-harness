from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import BudgetConfig


class BudgetExceeded(RuntimeError):
    """预算硬上限被触发。"""


@dataclass
class Spend:
    gpu_minutes: float = 0.0
    tokens: int = 0
    annotations: int = 0

    def add(self, other: "Spend") -> None:
        self.gpu_minutes += other.gpu_minutes
        self.tokens += other.tokens
        self.annotations += other.annotations


def cost_units(spend: Spend, cfg: BudgetConfig) -> float:
    """把三类消耗折算成同一量纲，用于"单位增益成本"与预算约束。"""
    return (
        spend.gpu_minutes
        + spend.tokens * cfg.token_cost_weight
        + spend.annotations * cfg.annotation_cost_weight
    )


class BudgetLedger:
    """带持久化的预算账本。

    每次扣费先校验硬上限，再落盘；进程重启后从 jsonl 恢复，保证评测中断可续。
    """

    def __init__(self, cfg: BudgetConfig, path: Path):
        self.cfg = cfg
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.spent = Spend()
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                s = row.get("spend", {})
                self.spent.gpu_minutes += float(s.get("gpu_minutes", 0.0))
                self.spent.tokens += int(s.get("tokens", 0))
                self.spent.annotations += int(s.get("annotations", 0))

    def _caps(self) -> Spend:
        return Spend(
            gpu_minutes=self.cfg.max_gpu_minutes,
            tokens=self.cfg.max_tokens,
            annotations=self.cfg.max_annotations,
        )

    def can_afford(self, delta: Spend) -> bool:
        caps = self._caps()
        return (
            self.spent.gpu_minutes + delta.gpu_minutes <= caps.gpu_minutes + 1e-9
            and self.spent.tokens + delta.tokens <= caps.tokens
            and self.spent.annotations + delta.annotations <= caps.annotations
        )

    def charge(
        self,
        *,
        gpu_minutes: float = 0.0,
        tokens: int = 0,
        annotations: int = 0,
        reason: str = "",
        cycle: int | None = None,
    ) -> Spend:
        delta = Spend(gpu_minutes=float(gpu_minutes), tokens=int(tokens), annotations=int(annotations))
        if not self.can_afford(delta):
            raise BudgetExceeded(
                f"预算不足: 需要 {delta}, 已用 {self.spent}, 上限 {self._caps()}"
            )
        self.spent.add(delta)
        row = {
            "ts": time.time(),
            "cycle": cycle,
            "reason": reason,
            "spend": asdict(delta),
            "total": asdict(self.spent),
            "cost_units": cost_units(self.spent, self.cfg),
        }
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return delta

    def remaining(self) -> dict:
        caps = self._caps()
        return {
            "gpu_minutes": round(caps.gpu_minutes - self.spent.gpu_minutes, 3),
            "tokens": caps.tokens - self.spent.tokens,
            "annotations": caps.annotations - self.spent.annotations,
        }

    def summary(self) -> dict:
        return {
            "spent": asdict(self.spent),
            "caps": asdict(self._caps()),
            "remaining": self.remaining(),
            "cost_units": round(cost_units(self.spent, self.cfg), 6),
        }
