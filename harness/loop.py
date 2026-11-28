from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .budget import BudgetExceeded, BudgetLedger, Spend, cost_units
from .config import PROJECT_ROOT, Config, ensure_dirs
from .data import feature_columns, load_frame, load_reference, load_streams
from .diagnose import diagnose
from .drift import classify_model_performance, detect_drift
from .gate import evaluate_dir, evaluate_gate
from .llm import LLMClient
from .lesson_bank import LessonBank
from .manifest import verify_manifest
from .policy import PolicyEngine
from .records import RecordStore
from .registry import ModelRegistry
from .sandbox import SandboxFactory
from .search import Candidate, SearchEngine
from .solution_tree import SolutionTree


class Harness:
    """五阶段闭环编排器。

    约束：核心流程不可被自我修改；策略层仅能改 cfg.policy_mutable 白名单内的参数。
    启动时先校验 CORE_MANIFEST.json，若编排核心文件被篡改则拒绝启动。
    """

    def __init__(self, cfg: Config):
        # ===== 受控 RSI 硬边界校验 =====
        verify_manifest()

        self.cfg = cfg
        ensure_dirs(cfg)
        self.records = RecordStore(
            cfg.paths.record_path,
            mlflow_enabled=cfg.mlflow_enabled,
            mlflow_tracking_uri=cfg.mlflow_tracking_uri,
        )
        self.ledger = BudgetLedger(cfg.budget, cfg.paths.budget_path)
        self.llm = LLMClient(cfg.llm, self.ledger)
        self.registry = ModelRegistry(cfg.paths.registry_dir, cfg.mlflow_enabled, cfg.mlflow_tracking_uri)
        self.search = SearchEngine(cfg, cfg.paths.state_dir)
        self.policy = PolicyEngine(cfg, cfg.paths.policy_path)
        self.runner = SandboxFactory.create(PROJECT_ROOT)

        # Kapso 经验库（策略记忆）+ AIDE 方案树（诊断归因）
        self.lessons = (
            LessonBank(cfg.paths.lessons_dir, cfg.lessons.harness_coord) if cfg.lessons.enabled else None
        )
        self.tree = SolutionTree.load(cfg.paths.tree_path)
        self._cycle_lessons: list[str] = []
        self.tracer = None
        if cfg.integrations.langfuse:
            try:
                from .integrations.tracking import Tracer

                self.tracer = Tracer(enabled=True)
            except Exception:
                self.tracer = None

        self.streams = load_streams(cfg)
        self.reference = load_reference(cfg) if cfg.paths.reference_csv.exists() else None
        self.features = feature_columns(self.reference, cfg) if self.reference is not None else []
        self.split_dir = cfg.paths.state_dir / "split"
        self.split_dir.mkdir(parents=True, exist_ok=True)
        self.ref_train = self.split_dir / "ref_train.csv"
        self.ref_val = self.split_dir / "ref_val.csv"
        self.cycle_dir = cfg.paths.state_dir / "cycles"
        self.cycle_dir.mkdir(parents=True, exist_ok=True)
        self.loop_state_path = cfg.paths.state_dir / "loop_state.json"

        self.frontier: list[dict[str, Any]] = []
        self._shard_sizes: list[int] | None = None
        state = self._load_loop_state()
        self.last_retrain_cycle = int(state.get("last_retrain_cycle", 0))
        self.degrade_streak = int(state.get("degrade_streak", 0))
        self.rollback_cooldown_until = int(state.get("rollback_cooldown_until", 0))
        self.acquired_path = cfg.paths.state_dir / "acquired_labels.json"
        try:
            self.acquired = set(json.loads(self.acquired_path.read_text(encoding="utf-8")))
        except Exception:
            self.acquired = set()

    # ---------- 状态 ----------

    def _load_loop_state(self) -> dict:
        if self.loop_state_path.exists():
            try:
                return json.loads(self.loop_state_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {}

    def _save_loop_state(self) -> None:
        self.loop_state_path.write_text(
            json.dumps(
                {
                    "last_retrain_cycle": self.last_retrain_cycle,
                    "degrade_streak": self.degrade_streak,
                    "rollback_cooldown_until": self.rollback_cooldown_until,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        self.acquired_path.write_text(json.dumps(sorted(self.acquired), ensure_ascii=False), encoding="utf-8")

    def _shard_size(self, idx: int) -> int:
        if self._shard_sizes is None:
            self._shard_sizes = []
            for p in self.streams:
                try:
                    self._shard_sizes.append(len(pd.read_csv(p)))
                except Exception:
                    self._shard_sizes.append(self.cfg.loop.stream_batch_size)
        return self._shard_sizes[idx]

    # ---------- 初始化 ----------

    def ensure_baseline(self) -> str:
        champ = self.registry.champion()
        if champ:
            return champ
        if self.reference is None:
            raise RuntimeError("缺少 reference.csv，请先执行 init-data 或放入官方数据")
        self._prepare_split()
        spec = {
            "train_window": 0,
            "include_reference": False,
            "feature_frac": 1.0,
            "recency_weight": 0.0,
            "max_iter": 200,
            "learning_rate": 0.08,
            "max_leaf_nodes": 31,
            "l2_regularization": 0.0,
            "threshold": "auto",
            "use_stream_labels": False,
        }
        out = self.cfg.paths.artifact_dir / "bootstrap"
        res = self.runner.run_trainer(
            spec=spec,
            reference=self.ref_train,
            train_shards=[self.ref_train],
            val_shard=self.ref_val,
            out_dir=out,
            target=self.cfg.target,
            id_col=self.cfg.id_column,
            positive_label=self.cfg.positive_label,
            seed=self.cfg.loop.seed,
            timeout_s=self.cfg.loop.max_train_seconds,
        )
        if not res.ok:
            raise RuntimeError(f"基线训练失败: {res.error} ({res.log_path})")
        spend = Spend(gpu_minutes=self._gpu_minutes(res), annotations=0)
        try:
            self.ledger.charge(gpu_minutes=spend.gpu_minutes, reason="bootstrap", cycle=0)
        except BudgetExceeded as exc:
            raise RuntimeError(f"基线训练超出预算: {exc}") from exc
        version = self.registry.register(
            out, res.metrics, spec, cycle=0, notes="bootstrap baseline", extra={"deploy_f1": res.metrics.get("f1", 0.0)}
        )
        self.registry.promote(version, cycle=0, reason="初始基线")
        self.records.log(
            stage="bootstrap",
            cycle=0,
            decision="promote",
            version=version,
            metrics=res.metrics,
            config=spec,
            cost={"gpu_minutes": round(spend.gpu_minutes, 4)},
            reason="建立静态基线（评测门槛对照）",
        )
        self.frontier.append({"cid": "bootstrap", "utility": 0.0, "metrics": res.metrics})
        return version

    def _prepare_split(self) -> None:
        if self.ref_train.exists() and self.ref_val.exists():
            return
        ref = self.reference
        idx = np.arange(len(ref))
        rng = np.random.default_rng(self.cfg.loop.seed)
        rng.shuffle(idx)
        cut = int(len(idx) * 0.7)
        ref.iloc[idx[:cut]].to_csv(self.ref_train, index=False)
        ref.iloc[idx[cut:]].to_csv(self.ref_val, index=False)

    def _gpu_minutes(self, res) -> float:
        """优先用 tag.json 里的真实 GPU 秒数，没有则用墙钟折算。"""
        if res.cost and res.cost.get("gpu_seconds") is not None and res.cost.get("gpu_available"):
            return float(res.cost["gpu_seconds"]) / 60.0
        wall_s = res.cost.get("wall_seconds", res.elapsed_s) if res.cost else res.elapsed_s
        return float(wall_s) * self.cfg.budget.gpu_min_per_train_second

    # ---------- 主循环 ----------

    def run(self, cycles: int | None = None) -> list[dict[str, Any]]:
        if self.reference is None:
            raise RuntimeError("缺少 reference.csv，请先执行 init-data")
        if not self.streams:
            raise RuntimeError("缺少 stream_*.csv，请先执行 init-data")
        self.ensure_baseline()
        n = cycles or self.cfg.loop.cycles
        summaries = []
        for i in range(1, n + 1):
            summaries.append(self.cycle(i))
        return summaries

    def cycle(self, i: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        stream_path = self.streams[(i - 1) % len(self.streams)]
        current = load_frame(stream_path)
        monitor = self._monitor(current)
        rollback = self._check_rollback(monitor, i)

        drift = detect_drift(
            self.reference, current, self.features, self.cfg, has_labels=self.cfg.target in current.columns
        )
        if rollback:
            drift.notes.append(f"本周期已回滚至 {rollback}")

        schema_issues = self._schema_issues(current)
        diagnosis = diagnose(drift, monitor, self.cfg, self.llm, schema_issues)
        self.records.log(
            stage="drift",
            cycle=i,
            stream=str(stream_path.name),
            metrics=drift.to_dict(),
            decision=drift.severity,
            reason=drift.notes[0] if drift.notes else "",
        )
        self.records.log(
            stage="diagnose",
            cycle=i,
            metrics=diagnosis.to_dict(),
            decision=diagnosis.cause,
            reason="; ".join(diagnosis.evidence[:3]),
        )

        # Kapso：先读"索引"，把适用的教训注入候选生成（只读索引，证据按需再读）
        lesson_ctx: dict[str, Any] = {"text": "", "cards": []}
        self._cycle_lessons = []
        if self.lessons is not None:
            try:
                lesson_ctx = self.lessons.ground(cause=diagnosis.cause, top_k=self.cfg.lessons.inject_top_k)
                self._cycle_lessons = list(lesson_ctx["cards"])
                self.records.log(
                    stage="lesson",
                    cycle=i,
                    decision="inject" if lesson_ctx["cards"] else "empty",
                    metrics={"cards": lesson_ctx["cards"], "index": lesson_ctx["text"]},
                    reason="经验库索引 → 候选假设（读取已记 pull-log，可追溯 exposure）",
                )
            except Exception as exc:
                self.records.log(stage="lesson", cycle=i, decision="error", reason=f"{type(exc).__name__}: {exc}")

        # Evidently / NannyML / alibi-detect 三路交叉验证（装了才真跑）
        if self.cfg.integrations.cross_check_drift and self.reference is not None:
            try:
                from .integrations.drift_backends import cross_check_drift

                xcheck = cross_check_drift(
                    self.reference, current.head(2000), self.features[:12],
                    out_dir=self.cycle_dir / f"cycle_{i:03d}",
                )
                self.records.log(
                    stage="drift_crosscheck",
                    cycle=i,
                    decision=xcheck["agreement"]["level"],
                    metrics=xcheck,
                    reason="三路交叉：≥2 路判漂移才升级，单路只作 warning",
                )
            except Exception as exc:
                self.records.log(stage="drift_crosscheck", cycle=i, decision="error", reason=f"{type(exc).__name__}: {exc}")

        idle = (
            diagnosis.cause == "none"
            and drift.severity == "none"
            and (i - self.last_retrain_cycle) < max(self.cfg.loop.force_retrain_every, 1)
        )
        candidates: list[dict[str, Any]] = []
        gate: dict[str, Any] | None = None
        promoted: str | None = None

        if not idle:
            if self.tracer is not None:
                with self.tracer.span("experiment", cycle=i, stream=stream_path.name) as _span:
                    candidates, promoted, gate = self._run_experiments(i, monitor, current, hint=lesson_ctx["text"])
                    _span.update(candidates=len(candidates), promoted=promoted)
            else:
                candidates, promoted, gate = self._run_experiments(i, monitor, current, hint=lesson_ctx["text"])
        else:
            self.records.log(
                stage="experiment",
                cycle=i,
                decision="skipped",
                reason="无漂移且未到强制刷新周期，保持 champion",
                utility=None,
            )

        # AIDE 方案树：把本轮实验挂到树上，供下一轮 draft/debug/improve 选择
        self._update_solution_tree(i, candidates)

        # Kapso：门禁结算写回证据（经验库自改进的可复算入口）
        if self.lessons is not None and gate is not None and self._cycle_lessons:
            try:
                self.lessons.record_gate_outcome(
                    self._cycle_lessons[0],
                    accepted=bool(gate.get("passed")),
                    gain=float(gate.get("gain", 0.0)),
                    campaign=f"cycle-{i}",
                    dataset=self.streams[(i - 1) % len(self.streams)].name,
                )
            except Exception:
                pass

        policy_event = self.policy.maybe_propose(self.records.load(), i, self.cfg.loop.policy_improve_eps)
        if policy_event:
            self.records.log(stage="policy", cycle=i, decision=policy_event["action"], metrics=policy_event, reason=policy_event.get("reason", ""))

        summary = {
            "cycle": i,
            "stream": stream_path.name,
            "monitor": monitor,
            "drift": drift.to_dict(),
            "diagnosis": diagnosis.to_dict(),
            "candidates": candidates,
            "gate": gate,
            "promoted": promoted,
            "champion": self.registry.champion(),
            "policy": policy_event,
            "rollback": rollback,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        (self.cycle_dir / f"cycle_{i:03d}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self._save_loop_state()
        return summary

    def _run_experiments(
        self, cycle: int, monitor: dict[str, Any], primary_df: pd.DataFrame, hint: str = ""
    ) -> tuple[list[dict], str | None, dict | None]:
        diagnosis_records = [r for r in self.records.load() if r.get("stage") == "diagnose" and r.get("cycle") == cycle]
        from .diagnose import Diagnosis

        d = diagnosis_records[-1]["metrics"] if diagnosis_records else {}
        diagnosis = Diagnosis(
            cause=d.get("cause", "none"),
            confidence=float(d.get("confidence", 0.0)),
            evidence=list(d.get("evidence", [])),
            actions=list(d.get("actions", ["hold"])),
            source=d.get("source", "rule"),
        )
        policy = self.policy.active()
        rng = np.random.default_rng(self.cfg.loop.seed + cycle)
        candidates = self.search.propose(
            diagnosis, policy, self.frontier, self.cfg.loop.candidates_per_cycle, rng, hint=hint
        )

        seen_shards = self.streams[: min(cycle, len(self.streams))]
        champion = self.registry.champion()
        champ_dir = self.registry.model_dir(champion) if champion else None
        # 排名基线用 champion 在当前流上的实测 F1，而不是训练期指标
        champ_current_f1 = float(monitor.get("current_f1", 0.0)) if monitor else 0.0

        results: list[dict[str, Any]] = []
        for idx, cand in enumerate(candidates):
            window = int(cand.spec.get("train_window", 0))
            used = seen_shards[-window:] if window > 0 else []
            # 标注配额只在"首次获取该分片标签"时计费，同一分片后续实验复用不重复扣
            new_shards = [p for p in used if p.name not in self.acquired]
            ann = 0
            if cand.spec.get("use_stream_labels"):
                ann = sum(self._shard_size(self.streams.index(p)) for p in new_shards)
            est = Spend(
                gpu_minutes=min(60.0, self.cfg.loop.max_train_seconds * self.cfg.budget.gpu_min_per_train_second),
                annotations=ann,
            )
            if not self.ledger.can_afford(est):
                self.records.log(stage="experiment", cycle=cycle, decision="budget_stop", reason="预算不足，提前结束本周期候选")
                break
            out = self.cfg.paths.artifact_dir / f"cycle_{cycle:03d}" / cand.cid
            res = self.runner.run_trainer(
                spec=cand.spec,
                reference=self.ref_train,
                train_shards=used,
                val_shard=self.ref_val,
                out_dir=out,
                target=self.cfg.target,
                id_col=self.cfg.id_column,
                positive_label=self.cfg.positive_label,
                seed=self.cfg.loop.seed + idx,
                timeout_s=self.cfg.loop.max_train_seconds,
            )
            gpu_min = self._gpu_minutes(res)
            try:
                spend = self.ledger.charge(gpu_minutes=gpu_min, annotations=ann, reason=f"train:{cand.cid}", cycle=cycle)
            except BudgetExceeded:
                self.records.log(stage="experiment", cycle=cycle, decision="budget_stop", reason="扣费触发上限")
                break
            if new_shards:
                self.acquired.update(p.name for p in new_shards)
                self._save_loop_state()

            if not res.ok:
                self.records.log(
                    stage="experiment",
                    cycle=cycle,
                    run_id=cand.cid,
                    decision="failed",
                    parent_id=cand.parent_id,
                    hypothesis=cand.hypothesis,
                    config=cand.spec,
                    metrics={},
                    cost={"gpu_minutes": round(gpu_min, 4), "annotations": ann},
                    reason=res.error,
                )
                continue

            try:
                primary_metrics = evaluate_dir(out, primary_df, self.cfg)
            except Exception as exc:
                primary_metrics = {"error": f"{type(exc).__name__}: {exc}"}
            primary_f1 = float(primary_metrics.get("f1", 0.0))
            gain = primary_f1 - champ_current_f1
            marginal = spend.gpu_minutes + spend.tokens * self.cfg.budget.token_cost_weight
            utility = gain / max(marginal, 1e-9)
            total_cost = cost_units(spend, self.cfg.budget)
            self.search.tell(cand, utility, cost_units=total_cost)
            row = {
                "run_id": cand.cid,
                "cycle": cycle,
                "stage": "experiment",
                "parent_id": cand.parent_id,
                "hypothesis": cand.hypothesis,
                "config": cand.spec,
                "metrics": res.metrics,
                "primary_metrics": primary_metrics,
                "cost": {
                    "gpu_minutes": round(gpu_min, 4),
                    "annotations": ann,
                    "cost_units": round(total_cost, 6),
                    "marginal_cost": round(marginal, 6),
                },
                "utility": round(utility, 6),
                "decision": "candidate",
                "reason": f"near_gain={gain:+.4f} / marginal={marginal:.4f}",
                "artifact_dir": str(out),
            }
            self.records.log(**row)
            self.frontier.append({"cid": cand.cid, "utility": utility, "metrics": res.metrics})
            self.frontier = sorted(self.frontier, key=lambda x: x["utility"], reverse=True)[:5]
            results.append(row)

        if not results:
            return [], None, None

        best = max(results, key=lambda r: r["utility"])
        guard_df = pd.read_csv(self.ref_val)
        gate = evaluate_gate(
            Path(best["artifact_dir"]),
            champ_dir,
            primary_df,
            guard_df,
            self.cfg,
            seed=self.cfg.loop.seed + cycle,
        )
        promoted = None
        if gate.passed:
            version = self.registry.register(
                Path(best["artifact_dir"]),
                best["metrics"],
                best["config"],
                cycle=cycle,
                notes=best["hypothesis"],
                extra={"deploy_f1": gate.candidate_f1, "deploy_cycle": cycle},
            )
            self.registry.promote(version, cycle=cycle, reason=gate.reason)
            self.last_retrain_cycle = cycle
            self.degrade_streak = 0
            promoted = version
            decision = "promote"
        else:
            decision = "reject"
        self.records.log(
            stage="gate",
            cycle=cycle,
            run_id=best["run_id"],
            decision=decision,
            metrics={**gate.to_dict(), "candidate_metrics": best["metrics"]},
            reason=gate.reason,
            version=promoted,
        )
        return results, promoted, gate.to_dict()

    def _update_solution_tree(self, cycle: int, results: list[dict[str, Any]]) -> None:
        """AIDE journal 移植：本轮候选挂到当前最优节点下，best 成为下一轮 improve 的父节点。"""
        if not results:
            return
        parent = self.tree.best()
        for row in results:
            metrics = row.get("primary_metrics") or {}
            node = self.tree.new_node(
                label=json.dumps(row.get("config", {}), ensure_ascii=False, sort_keys=True),
                plan=row.get("hypothesis", ""),
                parent=parent,
                metric=float(metrics["f1"]) if "f1" in metrics else None,
                analysis=row.get("reason", ""),
                exec_time=float(row.get("cost", {}).get("gpu_minutes", 0.0)),
            )
            node.term_out = json.dumps(row.get("metrics", {}), ensure_ascii=False)[:4000]
        self.tree.save(self.cfg.paths.tree_path)

    def _monitor(self, current: pd.DataFrame) -> dict[str, Any]:
        champ = self.registry.champion()
        if not champ or self.cfg.target not in current.columns:
            return {}
        meta = self.registry.meta(champ) or {}
        base_f1 = float(meta.get("extra", {}).get("deploy_f1") or meta.get("metrics", {}).get("f1", 0.0))
        try:
            import joblib

            model = joblib.load(self.registry.model_dir(champ) / "model.joblib")
            cfgj = json.loads((self.registry.model_dir(champ) / "config.json").read_text(encoding="utf-8"))
            feats = [c for c in cfgj.get("features", []) if c in current.columns]
            if not feats:
                return {}
            raw_t = cfgj.get("spec", {}).get("threshold", "auto")
            threshold = float(raw_t) if isinstance(raw_t, (int, float)) else float(meta.get("metrics", {}).get("threshold", 0.5))
            proba = model.predict_proba(current[feats].astype(float).values)[:, 1]
            metrics = classify_model_performance(
                current[self.cfg.target].values, proba, threshold, self.cfg.positive_label
            )
            cur_f1 = float(metrics["f1"])
            return {
                "champion": champ,
                "champion_ref_f1": base_f1,
                "current_f1": cur_f1,
                "drop": base_f1 - cur_f1,
                "metrics": metrics,
            }
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _check_rollback(self, monitor: dict[str, Any], cycle: int) -> str | None:
        if not monitor or "drop" not in monitor:
            return None
        if cycle <= self.rollback_cooldown_until:
            return None
        if float(monitor["drop"]) >= self.cfg.gate.rollback_drop:
            self.degrade_streak += 1
        else:
            self.degrade_streak = 0
        if self.degrade_streak >= self.cfg.gate.rollback_patience:
            prev = self.registry.rollback(cycle, reason=f"连续 {self.degrade_streak} 周期性能下降 {monitor['drop']:.4f}")
            self.degrade_streak = 0
            self.last_retrain_cycle = 0
            self.rollback_cooldown_until = cycle + 2  # 防止版本来回弹跳
            self.records.log(
                stage="rollback",
                cycle=cycle,
                decision="rollback" if prev else "no_previous",
                version=prev,
                metrics=monitor,
                reason="自动回滚：上线后性能退化超过容忍阈值",
            )
            return prev
        return None

    def _schema_issues(self, current: pd.DataFrame) -> list[str]:
        issues: list[str] = []
        missing = [c for c in self.reference.columns if c not in current.columns]
        if missing:
            issues.append(f"缺少字段: {missing[:3]}")
        for col in self.features[:6]:
            if col in current.columns and current[col].isna().mean() > 0.3:
                issues.append(f"{col} 缺失率过高")
        return issues

    # ---------- 运维命令 ----------

    def status(self) -> dict[str, Any]:
        return {
            "champion": self.registry.status(),
            "budget": self.ledger.summary(),
            "records": self.records.summary(),
            "policy": {"active": self.policy.active(), "pending": self.policy.state.get("pending")},
            "streams": len(self.streams),
            "llm_available": self.llm.available,
            "lessons": self.lessons.summary() if self.lessons is not None else None,
            "evolve": self.policy.evolver.stats() if getattr(self.policy, "evolver", None) is not None else None,
            "solution_tree": {"nodes": len(self.tree), "best": (self.tree.best().id if self.tree.best() else None)},
        }

    def force_rollback(self, reason: str = "manual") -> str | None:
        version = self.registry.rollback(9999, reason=reason)
        self.records.log(stage="rollback", cycle=9999, decision="manual", version=version, reason=reason)
        return version
