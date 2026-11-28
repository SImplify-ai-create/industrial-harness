from __future__ import annotations

from dataclasses import dataclass, field

from .config import Config
from .drift import DriftReport
from .llm import LLMClient

ALLOWED_CAUSES = {"data_drift", "concept_drift", "label_shift", "pipeline_bug", "none"}
ALLOWED_ACTIONS = {
    "retrain_full",
    "retrain_recent",
    "reweight_recent",
    "feature_prune",
    "recalibrate_threshold",
    "expand_search",
    "hold",
}

ACTION_BY_CAUSE = {
    "data_drift": ["retrain_recent", "feature_prune"],
    "concept_drift": ["retrain_recent", "reweight_recent", "expand_search"],
    "label_shift": ["recalibrate_threshold", "retrain_recent"],
    "pipeline_bug": ["hold"],
    "none": ["hold"],
}


@dataclass
class Diagnosis:
    cause: str
    confidence: float
    evidence: list[str] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    source: str = "rule"

    def to_dict(self) -> dict:
        return {
            "cause": self.cause,
            "confidence": round(self.confidence, 3),
            "evidence": self.evidence,
            "actions": self.actions,
            "source": self.source,
        }


def diagnose(
    drift: DriftReport,
    monitor: dict,
    cfg: Config,
    llm: LLMClient | None = None,
    schema_issues: list[str] | None = None,
) -> Diagnosis:
    """规则优先、LLM 增强。LLM 输出必须过白名单校验，冲突时不覆盖规则结论。"""
    d = cfg.drift
    perf_drop = float(monitor.get("drop", 0.0))
    evidence: list[str] = []
    cause = "none"
    confidence = 0.2
    source = "rule"

    if schema_issues:
        cause, confidence = "pipeline_bug", 0.9
        evidence.extend(schema_issues)
    elif drift.label_rate_shift >= d.label_rate_warn and drift.score < d.psi_warn:
        cause, confidence = "label_shift", 0.7
        evidence.append(f"标签正例率偏移 {drift.label_rate_shift:.3f}，特征分布稳定")
    elif perf_drop >= d.perf_drop_warn:
        if drift.score >= d.psi_warn:
            cause, confidence = "concept_drift", min(0.95, 0.6 + perf_drop)
            evidence.append(f"性能下降 {perf_drop:.3f} 且 PSI={drift.score:.3f}")
        else:
            cause, confidence = "concept_drift", 0.55
            evidence.append(f"特征分布稳定但性能下降 {perf_drop:.3f}（隐性概念漂移）")
    elif drift.severity in {"warning", "critical"}:
        cause, confidence = "data_drift", 0.65
        evidence.append(f"PSI={drift.score:.3f}，性能暂未显著下降")
    else:
        evidence.append("漂移指标未越阈")

    top = sorted(drift.features.items(), key=lambda kv: kv[1]["psi"], reverse=True)[:3]
    for name, vals in top:
        if vals["psi"] >= d.psi_warn:
            evidence.append(f"{name}: PSI={vals['psi']:.3f}")
    if drift.ks_hits:
        evidence.append(f"KS 显著特征 {len(drift.ks_hits)} 个")

    actions = list(ACTION_BY_CAUSE.get(cause, ["hold"]))

    if llm is not None and llm.available:
        payload = {
            "drift": drift.to_dict(),
            "monitor": monitor,
            "schema_issues": schema_issues or [],
            "allowed_causes": sorted(ALLOWED_CAUSES),
            "allowed_actions": sorted(ALLOWED_ACTIONS),
        }
        system = (
            "你是工业模型运维诊断器。根据漂移与性能证据判断根因。"
            "只输出 JSON：{cause, confidence, evidence, actions}；"
            "cause/actions 必须取自给定白名单，证据不足时 cause=none。"
        )
        out = llm.chat_json(system, str(payload))
        if out and out.get("cause") in ALLOWED_CAUSES:
            llm_cause = str(out["cause"])
            if llm_cause == cause or cause == "none":
                cause = llm_cause
            confidence = max(confidence, min(0.95, float(out.get("confidence", confidence))))
            extra = [str(x) for x in (out.get("evidence") or [])][:3]
            evidence.extend([x for x in extra if x not in evidence])
            acts = [str(a) for a in (out.get("actions") or []) if a in ALLOWED_ACTIONS]
            if acts:
                actions = list(dict.fromkeys(acts + actions))
            source = "hybrid"

    if cause == "none":
        actions = ["hold"]
    return Diagnosis(cause=cause, confidence=confidence, evidence=evidence, actions=actions, source=source)
