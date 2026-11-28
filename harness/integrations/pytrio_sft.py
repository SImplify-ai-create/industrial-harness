"""PyTRIO 官方千问 LoRA 微调：把 Harness 自己的运行轨迹做成 SFT 语料。

比赛要求的"持久化 Sampler 微调权重"就由这里的 `train()` 产出：
    save_weights_for_sampler() -> trio://... 路径，直接填进提交页。

三层输入（按可用性自动合并）：
    1. 老代已清洗的 agent 工具调用语料（sampler_sft / proposal_sft 的 jsonl）
    2. 本 Harness 的 experiments.jsonl（漂移 → 诊断、候选 → 门禁）
    3. 可选的额外 jsonl（--extra-corpus）

默认只做 dry-run：构建语料 + 估算 token + 打印计划；真训练必须 `--go --yes-spend`。
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from ..config import Config
from ..llm import _apply_chat_template

DIAG_SYSTEM = (
    "你是工业模型运维诊断器。根据漂移与性能证据判断根因。"
    "只输出 JSON：{cause, confidence, evidence, actions}；"
    "cause/actions 必须取自给定白名单，证据不足时 cause=none。"
)
GATE_SYSTEM = (
    "你是上线闸门审计器。根据候选与 champion 的对比证据，"
    "只输出 JSON：{passed, decision, reason}。"
)
ALLOWED_CAUSES = ["concept_drift", "data_drift", "label_shift", "none", "pipeline_bug"]
ALLOWED_ACTIONS = [
    "expand_search", "feature_prune", "hold", "recalibrate_threshold",
    "retrain_full", "retrain_recent", "reweight_recent",
]
DECISION_SYSTEM = (
    "你是工业模型自进化系统的决策智能体。根据结构化观测（指标、漂移、历史动作结果）"
    "选择一个动作，只输出 JSON：{\"action\": ..., ...参数}。"
)


# ---------------- 语料构建 ----------------

def collect_corpus(
    cfg: Config,
    legacy_paths: Iterable[str | Path] = (),
    extra_paths: Iterable[str | Path] = (),
    max_samples: int = 400,
    include_logs: bool = True,
) -> dict[str, Any]:
    """合并老代语料 + 本仓库实验记录 + agent 运行日志，返回 {"samples": [...], "sources": {...}}。"""
    samples: list[dict[str, Any]] = []
    sources: dict[str, int] = {}

    for path in [*legacy_paths, *extra_paths]:
        loaded = _load_chat_jsonl(Path(path))
        samples.extend(loaded)
        sources[str(path)] = len(loaded)

    generated = _records_to_pairs(cfg.paths.record_path)
    samples.extend(generated)
    sources[str(cfg.paths.record_path)] = len(generated)

    if include_logs:
        sessions = _agent_sessions(cfg)
        samples.extend(sessions)
        sources["agent_sessions"] = len(sessions)
        legacy_decisions = _legacy_decision_samples(cfg)
        samples.extend(legacy_decisions)
        sources["legacy_decisions"] = len(legacy_decisions)

    samples = _dedup(samples)
    if len(samples) > max_samples:
        samples = samples[:max_samples]
    return {
        "samples": samples,
        "sources": sources,
        "total": len(samples),
    }


def _dedup(samples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for sample in samples:
        key = hashlib.sha256(
            json.dumps(sample["messages"], ensure_ascii=False, sort_keys=True).encode("utf-8")
        ).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(sample)
    return out


def _agent_sessions(cfg: Config, limit_per_session: int = 12) -> list[dict[str, Any]]:
    """把 agent 每次工具调用变成一条 SFT 样本：任务+历史 → 下一步动作 JSON。"""
    from ..agent.coder import ACTIONS, SYSTEM as AGENT_SYSTEM

    samples: list[dict[str, Any]] = []
    for path in sorted((cfg.paths.state_dir / "lab").glob("*/.agent/last_result.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        task = str(data.get("task") or "")
        if not task:
            node = data.get("node") or {}
            try:
                label = node.get("label") or "{}"
                task = str(json.loads(label).get("task") or "")
            except (json.JSONDecodeError, TypeError):
                task = ""
        if not task:
            continue
        history: list[dict[str, Any]] = []
        for step in (data.get("transcript") or [])[:limit_per_session]:
            action = str(step.get("action") or "")
            if action in ACTIONS and step.get("ok") is not False:
                user = (
                    "任务：\n" + task
                    + "\n\n最近工具调用：\n"
                    + json.dumps(history[-6:], ensure_ascii=False)[:3000]
                )
                assistant = {
                    "thought": str(step.get("thought") or ""),
                    "action": action,
                    "args": step.get("args") or {},
                }
                samples.append({
                    "messages": [
                        {"role": "system", "content": AGENT_SYSTEM},
                        {"role": "user", "content": user},
                        {"role": "assistant", "content": json.dumps(assistant, ensure_ascii=False)},
                    ],
                    "meta": {"source": "agent_session", "session": path.parent.parent.name},
                })
            history.append({
                "step": step.get("step"), "action": action, "ok": step.get("ok"),
                "output": str(step.get("output") or "")[:200],
            })
    return samples


def default_decision_paths(cfg: Config) -> list[Path]:
    env = os.environ.get("HARNESS_LEGACY_DECISION")
    candidates: list[Path] = [Path(p) for p in env.split(os.pathsep) if p.strip()] if env else []
    legacy = cfg.paths.root.parent / "20261125-harnessv2" / "20261125-qwen训练" / "cpu-a-guide-20261110-v1"
    candidates.extend([
        legacy / "decision-data" / "records.jsonl",
        legacy / "harness-agent" / "sft-data.jsonl",
        legacy / "harness-llm" / "sft-data.jsonl",
    ])
    return [p for p in candidates if p.is_file()]


def _legacy_decision_samples(cfg: Config) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    for path in default_decision_paths(cfg):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "state" in obj and "targets" in obj:
                user = obj.get("state")
                answer = (obj.get("targets") or {}).get("action") or {}
            elif "observation" in obj:
                user = {"observation": obj["observation"], "history": []}
                answer = obj.get("decision") or {}
            else:
                continue
            samples.append({
                "messages": [
                    {"role": "system", "content": DECISION_SYSTEM},
                    {"role": "user", "content": json.dumps(user, ensure_ascii=False)},
                    {"role": "assistant", "content": json.dumps(answer, ensure_ascii=False)},
                ],
                "meta": {"source": "legacy_decision", "path": str(path)},
            })
    return samples


def _load_chat_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        messages = obj.get("messages") if isinstance(obj, dict) else None
        if isinstance(messages, list) and any(m.get("role") == "assistant" for m in messages if isinstance(m, dict)):
            rows.append({"messages": messages, "meta": obj.get("meta") or {}})
    return rows


def _records_to_pairs(record_path: Path) -> list[dict[str, Any]]:
    """experiments.jsonl → 诊断/门禁两类监督对（只用有真实结论的轮次）。"""
    if not record_path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in record_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    drift_by_cycle: dict[Any, dict[str, Any]] = {}
    for row in rows:
        if row.get("stage") == "drift" and isinstance(row.get("metrics"), dict):
            drift_by_cycle[row.get("cycle")] = row["metrics"]

    pairs: list[dict[str, Any]] = []
    for row in rows:
        stage = row.get("stage")
        cycle = row.get("cycle")
        if stage == "diagnose" and isinstance(row.get("metrics"), dict):
            payload = {
                "drift": drift_by_cycle.get(cycle, {}),
                "allowed_causes": ALLOWED_CAUSES,
                "allowed_actions": ALLOWED_ACTIONS,
            }
            pairs.append(_pair(DIAG_SYSTEM, payload, row["metrics"]))
        elif stage == "gate" and isinstance(row.get("metrics"), dict):
            m = row["metrics"]
            payload = {
                "candidate_f1": m.get("candidate_f1"),
                "champion_f1": m.get("champion_f1"),
                "gain": m.get("gain"),
                "ci": m.get("ci"),
                "guard_gain": m.get("guard_gain"),
            }
            answer = {"passed": bool(m.get("passed")), "decision": row.get("decision"), "reason": row.get("reason")}
            pairs.append(_pair(GATE_SYSTEM, payload, answer))
    return pairs


def _pair(system: str, user_payload: dict[str, Any], assistant_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True)},
            {"role": "assistant", "content": json.dumps(assistant_payload, ensure_ascii=False, sort_keys=True)},
        ],
        "meta": {"source": "experiments.jsonl"},
    }


def write_jsonl(samples: list[dict[str, Any]], out_path: str | Path) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(json.dumps({"messages": sample["messages"]}, ensure_ascii=False) + "\n")
    return out


# ---------------- 训练 ----------------

def plan(
    corpus: dict[str, Any],
    *,
    base_model: str,
    rank: int,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    max_seq_len: int,
    max_samples: int,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    samples = corpus["samples"][:max_samples]
    tokens = 0
    for sample in samples:
        text = _render_sample(sample["messages"], tokenizer)
        if tokenizer is not None:
            try:
                tokens += len(tokenizer.encode(text, add_special_tokens=False))
                continue
            except Exception:
                pass
        tokens += max(1, len(text) // 3)
    return {
        "base_model": base_model,
        "rank": rank,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "max_seq_len": max_seq_len,
        "samples": len(samples),
        "estimate_tokens": tokens,
        "estimated_train_tokens": tokens * epochs,
        "steps": int(np.ceil(max(1, len(samples)) / max(1, batch_size))) * epochs,
        "sources": corpus.get("sources", {}),
    }


def _render_sample(messages: list[dict[str, str]], tokenizer: Any | None) -> str:
    if tokenizer is not None:
        try:
            return _apply_chat_template(tokenizer, messages, add_generation_prompt=False)
        except Exception:
            pass
    return "\n".join(f"{m.get('role')}: {m.get('content')}" for m in messages)


def build_datums(samples: list[dict[str, Any]], tokenizer: Any, max_seq_len: int) -> list[Any]:
    """把 chat 样本转成 Datum：prompt 段 mask=0，只对 assistant 段算损失。"""
    import pytrio as trio

    datums: list[Any] = []
    for sample in samples:
        messages = sample["messages"]
        full = _apply_chat_template(tokenizer, messages, add_generation_prompt=False)
        prompt = _apply_chat_template(tokenizer, messages[:-1], add_generation_prompt=True)
        ids = list(tokenizer.encode(full, add_special_tokens=False))
        pids = list(tokenizer.encode(prompt, add_special_tokens=False))
        boundary = len(pids) if ids[: len(pids)] == pids else 0
        if len(ids) > max_seq_len:
            # 从左侧截断 prompt，保留完整的 assistant 监督段
            shift = len(ids) - max_seq_len
            ids = ids[shift:]
            boundary = max(0, boundary - shift)
        mask = [0] * min(boundary, len(ids)) + [1] * max(0, len(ids) - boundary)
        if len(ids) < 4 or sum(mask[1:]) == 0:
            continue
        datums.append(
            trio.Datum(
                model_input=trio.ModelInput.from_ints(ids[:-1]),
                loss_fn_inputs={
                    "target_tokens": np.asarray(ids[1:], dtype=np.int32),
                    "weights": np.asarray(mask[1:], dtype=np.float32),
                },
            )
        )
    return datums


def train(
    cfg: Config,
    *,
    out_dir: str | Path | None = None,
    legacy_paths: Iterable[str | Path] = (),
    extra_paths: Iterable[str | Path] = (),
    base_model: str | None = None,
    rank: int = 16,
    epochs: int = 1,
    learning_rate: float = 1e-4,
    batch_size: int = 4,
    max_seq_len: int = 1024,
    max_samples: int = 64,
    name: str | None = None,
    resume_path: str | None = None,
    resume_mode: str = "state",
    save_state: bool = True,
    state_name: str | None = None,
    go: bool = False,
    yes_spend: bool = False,
) -> dict[str, Any]:
    out = Path(out_dir) if out_dir else (cfg.paths.state_dir / "pytrio_sft")
    out.mkdir(parents=True, exist_ok=True)
    corpus = collect_corpus(cfg, legacy_paths=legacy_paths, extra_paths=extra_paths,
                            max_samples=max_samples)
    corpus_path = write_jsonl(corpus["samples"], out / "train.jsonl")
    model = base_model or cfg.llm.pytrio_model

    if not corpus["samples"]:
        return {"status": "empty_corpus", "corpus": str(corpus_path), "sources": corpus["sources"]}

    if not go:
        summary = plan(
            corpus,
            base_model=model, rank=rank, epochs=epochs, learning_rate=learning_rate,
            batch_size=batch_size, max_seq_len=max_seq_len, max_samples=max_samples,
        )
        summary["resume_path"] = resume_path
        summary["resume_mode"] = resume_mode if resume_path else None
        return {"status": "dry_run", "corpus": str(corpus_path), "plan": summary,
                "sources": corpus["sources"], "total": corpus["total"]}

    if not yes_spend:
        return {
            "status": "refused_spend",
            "corpus": str(corpus_path),
            "reason": "真训练会消耗 PyTRIO 额度；确认后加 --yes-spend",
        }

    import pytrio as trio

    api_key = os.environ.get(cfg.llm.pytrio_api_key_env) or None
    base_url = (cfg.llm.pytrio_base_url or os.environ.get("PYTRIO_BASE_URL") or "").strip()
    if base_url or api_key:
        trio.configure(base_url=base_url or None, api_key=api_key)

    t0 = time.time()
    run_id = name or f"industrial-harness-{int(t0)}"
    service = trio.ServiceClient(api_key=api_key)
    resumed = False
    if resume_path:
        if resume_mode == "state" and hasattr(service, "create_training_client_from_state_with_optimizer"):
            training = service.create_training_client_from_state_with_optimizer(path=resume_path)
            resumed = True
        elif hasattr(service, "create_training_client_from_state"):
            training = service.create_training_client_from_state(path=resume_path)
            resumed = True
            resume_mode = "weights"
        else:
            return {"status": "resume_unsupported", "resume_path": resume_path}
    else:
        training = service.create_lora_training_client(
            base_model=model, rank=rank, seed=0, train_mlp=True, train_attn=True, train_unembed=True
        )
    tokenizer = training.get_tokenizer()
    datums = build_datums(corpus["samples"][:max_samples], tokenizer, max_seq_len)
    if not datums:
        return {"status": "no_datums", "corpus": str(corpus_path)}

    steps = 0
    token_count = 0
    last_metrics: dict[str, float] = {}
    log_path = out / "train_log.jsonl"
    with open(log_path, "a", encoding="utf-8") as log_fh:
        for epoch in range(max(1, epochs)):
            for start in range(0, len(datums), max(1, batch_size)):
                batch = datums[start : start + max(1, batch_size)]
                fb = training.forward_backward(data=batch, loss_fn="cross_entropy").result()
                last_metrics = {k: float(v) for k, v in (getattr(fb, "metrics", {}) or {}).items()}
                training.optim_step(trio.AdamParams(learning_rate=learning_rate)).result()
                steps += 1
                batch_tokens = sum(len(d.model_input) for d in batch)
                token_count += batch_tokens
                log_fh.write(json.dumps({
                    "ts": round(time.time() - t0, 2), "run_id": run_id, "epoch": epoch + 1,
                    "step": steps, "batch": len(batch), "tokens": batch_tokens,
                    "metrics": last_metrics, "resumed": resumed,
                }, ensure_ascii=False) + "\n")
                log_fh.flush()

    state_path, state_error = None, None
    if save_state and hasattr(training, "save_state"):
        try:
            state = training.save_state(name=state_name or f"{run_id}-state").result()
            state_path = getattr(state, "path", None)
        except Exception as exc:
            state_error = f"{type(exc).__name__}: {exc}"

    weights = training.save_weights_for_sampler(name=run_id).result()
    result = {
        "status": "trained",
        "trio_path": weights.path,
        "weights": {"path": weights.path, "model": weights.model, "size": weights.size},
        "train_state_path": state_path,
        "state_error": state_error,
        "resume_path": resume_path,
        "resume_mode": resume_mode if resume_path else None,
        "resumed": resumed,
        "base_model": model,
        "corpus": str(corpus_path),
        "samples": len(datums),
        "epochs": epochs,
        "steps": steps,
        "rank": rank,
        "learning_rate": learning_rate,
        "train_tokens": token_count,
        "last_metrics": last_metrics,
        "train_log": str(log_path),
        "elapsed_s": round(time.time() - t0, 1),
        "sources": corpus["sources"],
    }
    (out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(out / "runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(result, ensure_ascii=False) + "\n")
    return result


def default_legacy_paths() -> list[Path]:
    """老代已清洗的 agent 语料位置；支持 HARNESS_LEGACY_SFT 覆盖（os.pathsep 分隔）。"""
    candidates: list[Path] = []
    env = os.environ.get("HARNESS_LEGACY_SFT")
    if env:
        candidates.extend(Path(p) for p in env.split(os.pathsep) if p.strip())
    candidates.extend(
        [
            Path(r"D:\智能比赛\platform_submit_20261112\sampler_sft\train.jsonl"),
            Path(r"D:\智能比赛\platform_submit_20261112\proposal_sft\train_v5b1.jsonl"),
        ]
    )
    return [p for p in candidates if p.is_file()]


def probe(cfg: Config, weight_path: str, prompt: str, max_tokens: int = 64) -> dict[str, Any]:
    """用保存的权重起一个采样客户端，证明 trio:// 路径可用。"""
    import pytrio as trio

    api_key = os.environ.get(cfg.llm.pytrio_api_key_env) or None
    service = trio.ServiceClient(api_key=api_key)
    sampling = service.create_sampling_client(base_model=cfg.llm.pytrio_model, model_path=weight_path)
    tokenizer = sampling.get_tokenizer()
    text = _apply_chat_template(tokenizer, [{"role": "user", "content": prompt}], add_generation_prompt=True)
    ids = tokenizer.encode(text, add_special_tokens=False)
    resp = sampling.sample(
        prompt=trio.ModelInput.from_ints(list(ids)),
        sampling_params=trio.SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=cfg.llm.pytrio_seed),
        num_samples=1,
        return_text=True,
    ).result()
    return {
        "weight_path": weight_path,
        "text": (resp.sequences[0].text or "") if resp.sequences else "",
        "input_tokens": resp.input_tokens,
        "output_tokens": resp.output_tokens,
    }
