from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import Config
from .diagnose import Diagnosis


@dataclass
class Candidate:
    cid: str
    spec: dict[str, Any]
    hypothesis: str
    parent_id: str | None = None
    trial: Any = field(default=None, repr=False)
    source: str = "optuna"


class SearchEngine:
    """实验优化：Optuna TPE 负责参数搜索，诊断结论与策略层共同约束搜索空间。

    未安装 Optuna 时自动降级为随机搜索，接口不变。
    """

    def __init__(self, cfg: Config, state_dir: Path):
        self.cfg = cfg
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.study = None
        try:
            import optuna  # type: ignore

            optuna.logging.set_verbosity(optuna.logging.WARNING)
            storage = f"sqlite:///{(self.state_dir / 'optuna.db').as_posix()}"
            # 多目标：第一目标 utility 最大化，第二目标 cost_units 最小化
            self.study = optuna.create_study(
                study_name="industrial-harness",
                storage=storage,
                load_if_exists=True,
                directions=["maximize", "minimize"],
                sampler=optuna.samplers.TPESampler(seed=cfg.loop.seed),
            )
        except Exception:
            self.study = None

    def propose(
        self,
        diagnosis: Diagnosis,
        policy: dict[str, Any],
        frontier: list[dict[str, Any]],
        n: int,
        rng: np.random.Generator,
        hint: str = "",
    ) -> list[Candidate]:
        explore = rng.random() < float(policy.get("explore_ratio", 0.25))
        parent = max(frontier, key=lambda x: x.get("utility", float("-inf")), default=None)
        out: list[Candidate] = []
        for _ in range(n):
            spec = self._sample(policy, diagnosis, rng, explore)
            hypothesis = self._hypothesis(diagnosis, parent, explore, hint)
            cand = Candidate(
                cid=uuid.uuid4().hex[:8],
                spec=spec,
                hypothesis=hypothesis,
                parent_id=parent.get("cid") if parent else None,
                source="optuna" if self.study is not None else "random",
            )
            self.attach_trial(cand)
            out.append(cand)
        return out

    def _sample(
        self, policy: dict[str, Any], diagnosis: Diagnosis, rng: np.random.Generator, explore: bool
    ) -> dict[str, Any]:
        raw = self._raw_params()
        spec: dict[str, Any] = {
            "max_iter": int(raw["max_iter"]),
            "learning_rate": float(raw["learning_rate"]),
            "max_leaf_nodes": int(raw["max_leaf_nodes"]),
            "l2_regularization": float(raw["l2"]),
            "feature_frac": float(np.clip(raw["feature_frac"] * policy.get("feature_frac", 1.0), 0.4, 1.0)),
            "recency_weight": float(np.clip(raw["recency_weight"] * policy.get("recency_weight", 1.0), 0.0, 1.0)),
            "train_window": int(min(raw["train_window"], policy.get("train_window", 4))),
            "include_reference": True,
            "use_stream_labels": True,
            "threshold": "auto",
        }
        # 诊断结论只在"利用"分支压缩空间，探索分支保持全空间以免早熟
        if not explore:
            if "feature_prune" in diagnosis.actions:
                spec["feature_frac"] = min(spec["feature_frac"], 0.85)
            if "retrain_recent" in diagnosis.actions:
                spec["train_window"] = max(1, spec["train_window"])
            if "reweight_recent" in diagnosis.actions:
                spec["recency_weight"] = max(0.5, spec["recency_weight"])
            if "recalibrate_threshold" in diagnosis.actions:
                spec["threshold"] = "auto"
            if "retrain_full" in diagnosis.actions:
                spec["train_window"] = 4
        return spec

    def _raw_params(self) -> dict[str, Any]:
        if self.study is None:
            return {
                "max_iter": np.random.randint(80, 400),
                "learning_rate": float(np.exp(np.random.uniform(np.log(0.02), np.log(0.3)))),
                "max_leaf_nodes": int(np.random.choice([15, 23, 31, 47, 63])),
                "l2": float(np.exp(np.random.uniform(np.log(1e-4), np.log(1.0)))),
                "feature_frac": float(np.random.uniform(0.5, 1.0)),
                "recency_weight": float(np.random.uniform(0.0, 1.0)),
                "train_window": int(np.random.randint(0, 5)),
            }
        trial = self.study.ask()
        params = {
            "max_iter": trial.suggest_int("max_iter", 80, 400, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_leaf_nodes": trial.suggest_categorical("max_leaf_nodes", [15, 23, 31, 47, 63]),
            "l2": trial.suggest_float("l2", 1e-4, 1.0, log=True),
            "feature_frac": trial.suggest_float("feature_frac", 0.5, 1.0),
            "recency_weight": trial.suggest_float("recency_weight", 0.0, 1.0),
            "train_window": trial.suggest_int("train_window", 0, 4),
        }
        self._pending_trial = trial
        return params

    def attach_trial(self, candidate: Candidate) -> None:
        if self.study is not None and hasattr(self, "_pending_trial"):
            candidate.trial = self._pending_trial
            del self._pending_trial

    def tell(self, candidate: Candidate, utility: float, cost_units: float = 0.0) -> None:
        if self.study is None or candidate.trial is None:
            return
        try:
            # 多目标：utility 最大化 + cost_units 最小化
            self.study.tell(candidate.trial, values=[float(utility), float(cost_units)])
        except Exception:
            pass

    @staticmethod
    def _hypothesis(diagnosis: Diagnosis, parent: dict[str, Any] | None, explore: bool, hint: str = "") -> str:
        if explore:
            base = "探索分支：放宽搜索空间，验证是否已陷入局部最优"
        elif parent:
            pm = parent.get("metrics", {}).get("f1")
            base = f"沿父实验 {parent.get('cid')} 改进"
            if pm is not None:
                base += f"（父 F1={pm:.4f}）"
        else:
            base = "无历史前沿，建立首个可行基线"
        text = f"{base}；诊断={diagnosis.cause}，动作={','.join(diagnosis.actions[:2])}"
        if hint:
            # Kapso 经验库的卡片规则以"教训"形式进入候选假设，便于事后归因
            first = next((line.strip() for line in hint.splitlines() if line.strip().startswith("—")), "")
            text += f"；教训：{first.lstrip('— ')[:120] or '见经验库索引'}"
        return text
