"""PyTRIO 决策模型（PyTRIO-Jev 协议）：把"选动作"从生成任务降为单 token 候选分类。

为什么不是普通 SFT：反事实基准里 continue / reweight / widen_and_reweight 的决策参数
（崩塌类权重 = 基线 × crash_boost；hidden = min(128, 2×当前宽度)）全部由观测唯一决定，
真正要学的只是选哪个动作。所以按 Decision Model 协议：输入 = active 提示词 + 观测 +
assistant 骨架 {"action": "decision"}，只在 marker 前一位置用 cross_entropy 监督正确候选
符号（A/B/C），其余位置权重为 0；推理时读同一位置的 top-k 得到动作分布；参数由
parameterize() 确定性补全。训练与推理共用同一 chat 模板、marker 定位和候选映射。

语料与隔离
- 只用冻结基准 dev 里 gold 明确的记录（按观测组去重），test 全程封存，本模块不提供 test 评测；
- 提示词轨评估切片所在的观测组也排除：那 20 条是决策模型的留出打分集，与 v1 的 0.30 可直接对比；
- extra 旧代语料只在观测不与基准任何行重复时才并入（重复的无论是 dev 还是 test 都拒绝）。

花钱与 key
- 默认 dry-run；只有 go=True 且 yes_spend=True 才发起远端训练，且训练前先过预算账本；
- API key 只读 cfg.llm.pytrio_api_key_env 指定的环境变量，不落盘。

尚未实测的部分（第一次真训练时必须核对）
- topk_prompt_logprobs 的下标约定：这里不靠记忆，用响应自带的 prompt_logprobs 实测定位，
  对不上直接报错，绝不静默读错位置；
- ForwardBackwardOutput.metrics 的键名：原样落盘，不假设里有 "loss"。
"""
import importlib.util
import json
import math
import os
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ACTIONS = ("continue", "reweight", "widen_and_reweight")
SYMBOLS = {"continue": "A", "reweight": "B", "widen_and_reweight": "C"}   # 候选顺序固定
MARKER = "decision"                    # 必须是单 token
SKELETON = '{"action": "%s"}' % MARKER  # assistant 骨架：候选符号替换 marker 的位置
MAX_HIDDEN = 128
CLASSES = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")


# ----------------------------------------------------------------- 参数规则

def parameterize(action, observation):
    """动作 → 完整决策 JSON。与反事实跑分时的参数化逐项一致
    （tools/counterfactual_bench.probe_start）：崩塌类权重 = 基线 × crash_boost，
    加宽 = min(128, 2×当前宽度)。tests 用全部反事实记录回归校验。"""
    if action not in ACTIONS:
        raise ValueError("unknown action %r" % action)
    base = observation.get("base_class_weights") or {}
    crashed = observation.get("crashed") or []
    boost = observation["state"]["crash_boost"]
    decision = {"action": action}
    if action != "continue":
        # 注意：观测里的 base_class_weights 已取整到 4 位，而反事实实际用的是未取整的基线，
        # 所以这里只能复现到约 1e-4 的相对精度（tests 按容差回归）。
        decision["class_weights"] = [base[name] * boost if name in crashed else base[name]
                                     for name in CLASSES]
    if action == "widen_and_reweight":
        decision["hidden"] = min(MAX_HIDDEN, observation["state"]["hidden"] * 2)
    return decision


# ----------------------------------------------------------------- 提示词目录

def catalog(cfg):
    """提示词目录 tools/prompt_registry.py：决策模型与提示词轨共用同一份 active 提示词和观测模板。"""
    path = Path(cfg.paths.root) / "tools" / "prompt_registry.py"
    spec = importlib.util.spec_from_file_location("prompt_catalog", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------- 编码（训练/推理共用）

def _single_token(tokenizer, text, label):
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if len(ids) != 1:
        raise ValueError("%s %r 不是单 token（%d 个），无法做 marker 稀疏监督" % (label, text, len(ids)))
    return ids[0]


class DecisionEncoder:
    """观测 → (完整 token 序列, marker 下标)。训练与推理共用，杜绝模板漂移。"""

    def __init__(self, tokenizer, system, catalog):
        """catalog 是 tools/prompt_registry 模块：观测模板只能来自它，不在这里另写一份。"""
        from harness.llm import _apply_chat_template

        self.tokenizer, self.system = tokenizer, system
        self._template = _apply_chat_template
        self.user_prompt = catalog.user_prompt
        self.marker_id = _single_token(tokenizer, MARKER, "marker")
        self.symbol_ids = {action: _single_token(tokenizer, symbol, "候选符号")
                           for action, symbol in SYMBOLS.items()}

    def encode(self, observation):
        messages = [{"role": "system", "content": self.system},
                    {"role": "user", "content": self.user_prompt(observation)}]
        prompt = self._template(self.tokenizer, messages, add_generation_prompt=True)
        full = self._template(self.tokenizer, messages + [{"role": "assistant", "content": SKELETON}],
                              add_generation_prompt=False)
        ids = list(self.tokenizer.encode(full, add_special_tokens=False))
        prompt_ids = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        if ids[:len(prompt_ids)] != prompt_ids:
            raise ValueError("assistant 骨架与前缀的 token 不连续，marker 定位不可靠")
        tail = ids[len(prompt_ids):]
        if tail.count(self.marker_id) != 1:
            raise ValueError("assistant 骨架里 marker 必须恰好出现一次（实际 %d 次）" % tail.count(self.marker_id))
        return {"ids": ids, "marker": len(prompt_ids) + tail.index(self.marker_id)}


def sparse_targets(encoder, encoded, gold_action):
    """右移对齐后的 (target, weight)：只有 marker 前一位置 target=正确候选符号、weight=1。"""
    if gold_action not in ACTIONS:
        raise ValueError("unknown gold action %r" % gold_action)
    ids, marker = encoded["ids"], encoded["marker"]
    targets = list(ids[1:])
    weights = [0.0] * len(targets)
    targets[marker - 1] = encoder.symbol_ids[gold_action]
    weights[marker - 1] = 1.0
    return targets, weights


def decision_datum(encoder, observation, gold_action):
    """观测 + gold 动作 → PyTRIO Datum（marker 位置稀疏监督）。"""
    import pytrio as trio

    encoded = encoder.encode(observation)
    targets, weights = sparse_targets(encoder, encoded, gold_action)
    return trio.Datum(
        model_input=trio.ModelInput.from_ints(encoded["ids"][:-1]),
        loss_fn_inputs={
            "target_tokens": np.asarray(targets, dtype=np.int32),
            "weights": np.asarray(weights, dtype=np.float32),
        },
    )


# ----------------------------------------------------------------- 语料

def observation_key(observation):
    import hashlib

    raw = json.dumps({k: v for k, v in observation.items() if not k.startswith("_")},
                     sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def slice_ids(slice_path):
    return set(json.loads(Path(slice_path).read_text(encoding="utf-8"))["ids"])


def build_training_set(bench_path, slice_path=None, extra_paths=()):
    """冻结基准 → 训练记录（dev、gold 明确、观测组去重、评估切片所在组排除）。"""
    excluded = set()
    if slice_path:
        frozen = slice_ids(slice_path)
        excluded = {row["observation_group"] for row in read_jsonl(bench_path) if row["id"] in frozen}
    known = {observation_key(row["observation"]): row["split"] for row in read_jsonl(bench_path)}
    records, seen, blocked = [], set(excluded), []
    for row in read_jsonl(bench_path):
        if row["split"] != "dev" or row["gold_action"] not in ACTIONS:
            continue
        if row["observation_group"] in seen:
            continue
        seen.add(row["observation_group"])
        records.append({"observation": row["observation"], "gold_action": row["gold_action"],
                        "group": row["observation_group"], "source": "bench:%s" % row["id"]})
    bench_groups = len(records)
    for path in extra_paths or ():
        for record in read_jsonl(path):
            observation = record.get("observation") or (record.get("state") or {}).get("observation")
            gold = record.get("gold_action") or (record.get("targets") or {}).get("action", {}).get("label")
            if observation is None or gold not in ACTIONS:
                blocked.append({"file": str(path), "reason": "缺观测或 gold 动作"})
                continue
            key = observation_key(observation)
            if key in known:
                blocked.append({"file": str(path),
                                "reason": "与基准 %s 观测重复" % known[key]})
                continue
            known[key] = "extra"
            records.append({"observation": observation, "gold_action": gold,
                            "group": key[:16], "source": str(path)})
    return {"records": records, "bench_groups": bench_groups,
            "excluded_slice_groups": len(excluded), "blocked": blocked}


def slice_records(bench_path, slice_path):
    """冻结评估切片里的记录（dev）：决策模型的留出打分集，与提示词轨同一批。"""
    frozen = slice_ids(slice_path)
    return [row for row in read_jsonl(bench_path) if row["id"] in frozen and row["gold_action"]]


def corpus_stats(records):
    return {"records": len(records),
            "gold": dict(Counter(record["gold_action"] for record in records)),
            "hidden": dict(Counter(record["observation"]["state"]["hidden"] for record in records)),
            "crash_boost": dict(Counter(record["observation"]["state"]["crash_boost"] for record in records))}


# ----------------------------------------------------------------- 推理

def marker_entry(response, encoded, marker_id):
    """定位"预测 marker 那个 token"的 top-k 条目下标并返回它。

    不依赖对 SDK 下标约定的记忆：响应自带的 prompt_logprobs[marker] 是 marker token 实际的
    logprob，正确条目必然包含 (marker_id, 同一数值)。两种可能的下标都对不上就报错。
    """
    marker = encoded["marker"]
    own = (response.prompt_logprobs or [])
    actual = own[marker] if marker < len(own) else None
    if actual is None:
        raise RuntimeError("响应没有 prompt_logprobs，无法自检 marker 下标")
    topk = response.topk_prompt_logprobs or []
    for index in (marker - 1, marker):
        if 0 <= index < len(topk):
            hits = [value for token, value in (topk[index] or []) if int(token) == marker_id]
            if hits and math.isclose(hits[0], actual, abs_tol=1e-3):
                return index
    raise RuntimeError("无法定位预测 marker 的 top-k 条目（marker=%d，input_tokens=%s）"
                       % (marker, response.input_tokens))


def decode(response, encoder, encoded):
    """marker 位置的候选分布 → 动作。候选符号不在 top-k 里就记 failure，不猜。"""
    if response.input_tokens != len(encoded["ids"]):
        raise RuntimeError("input_tokens=%s != 本地编码长度 %d（模板/分词漂移）"
                           % (response.input_tokens, len(encoded["ids"])))
    entry = response.topk_prompt_logprobs[marker_entry(response, encoded, encoder.marker_id)] or []
    inverse = {token: action for action, token in encoder.symbol_ids.items()}
    scores = {inverse[token]: value for token, value in entry if token in inverse}
    missing = [action for action in ACTIONS if action not in scores]
    if missing:
        return {"action": None, "scores": scores, "failure": "候选不在 top-k：%s" % missing}
    best = max(scores, key=scores.get)
    return {"action": best, "scores": scores, "failure": ""}


def decide(sampling_client, encoder, observation):
    """观测 → 动作（单 token 分类，temperature=0）。"""
    import pytrio as trio

    encoded = encoder.encode(observation)
    response = sampling_client.sample(
        prompt=trio.ModelInput.from_ints(encoded["ids"]), num_samples=1,
        sampling_params=trio.SamplingParams(max_tokens=1, temperature=0.0),
        include_prompt_logprobs=True, topk_prompt_logprobs=8,
    ).result()
    choice = decode(response, encoder, encoded)
    if choice["action"]:
        choice["decision"] = parameterize(choice["action"], observation)
    return choice


# ----------------------------------------------------------------- 训练与评测

def _client(cfg):
    """与 pytrio_sft 相同的鉴权方式：key 只从环境变量读，不落盘。"""
    import pytrio as trio

    api_key = os.environ.get(cfg.llm.pytrio_api_key_env) or None
    base_url = (cfg.llm.pytrio_base_url or os.environ.get("PYTRIO_BASE_URL") or "").strip()
    if base_url or api_key:
        trio.configure(base_url=base_url or None, api_key=api_key)
    return trio.ServiceClient(api_key=api_key)


def train_decision_model(cfg, records, out_dir=None, *, go=False, yes_spend=False, epochs=3,
                         rank=16, learning_rate=1e-4, batch_size=4, seed=0,
                         estimated_minutes=5.0, name=None):
    """LoRA 微调基座成决策模型。

    双闸门：go=False 只出计划；go=True 但 yes_spend=False 拒绝；两道都过还要先过预算账本
    （estimated_minutes 是提交前的估时，训练后按实际耗时记账）。token 用量要远端分词器才能
    预估，dry-run 不连接远端，所以计划里不给 token 估计。
    """
    from harness.budget import BudgetLedger, Spend

    if not records:
        return {"status": "empty_corpus", "reason": "没有可训练的 gold 观测组，先扩反事实基准"}
    out_dir = Path(out_dir) if out_dir else Path(cfg.paths.state_dir) / "pytrio_decision"
    out_dir.mkdir(parents=True, exist_ok=True)
    batches = math.ceil(len(records) / batch_size)
    plan = {"records": len(records), "corpus_stats": corpus_stats(records), "epochs": epochs,
            "batches_per_epoch": batches, "forward_backward_calls": batches * epochs,
            "rank": rank, "learning_rate": learning_rate, "batch_size": batch_size,
            "estimated_gpu_minutes": estimated_minutes}
    if not go:
        return {"status": "dry_run", "out": str(out_dir), "plan": plan}
    if not yes_spend:
        return {"status": "refused_spend", "out": str(out_dir), "plan": plan,
                "reason": "远端训练会消耗 PyTRIO 额度；确认后传 yes_spend=True（CLI 加 --yes-spend）"}
    ledger = BudgetLedger(cfg.budget, cfg.paths.budget_path)
    if not ledger.can_afford(Spend(gpu_minutes=estimated_minutes, tokens=0, annotations=0)):
        return {"status": "refused_budget", "out": str(out_dir), "plan": plan,
                "reason": "预算账本余额不足以覆盖预估 %.1f GPU 分钟" % estimated_minutes}

    import pytrio as trio

    service = _client(cfg)
    training = service.create_lora_training_client(
        base_model=cfg.llm.pytrio_model, rank=rank, seed=seed,
        train_mlp=True, train_attn=True, train_unembed=True)
    system = catalog(cfg).load()["text"]
    encoder = DecisionEncoder(training.get_tokenizer(), system, catalog(cfg))

    # 按动作轮转排批，避免同批全是同一动作；每条样本只在 marker 处监督 1 个 token
    buckets = {action: [r for r in records if r["gold_action"] == action] for action in ACTIONS}
    ordered = []
    while any(buckets.values()):
        for action in ACTIONS:
            if buckets[action]:
                ordered.append(buckets[action].pop())
    datums = [decision_datum(encoder, record["observation"], record["gold_action"])
              for record in ordered]

    run_id = name or "decision-%d" % int(time.time())
    started = time.time()
    history = []
    for epoch in range(1, epochs + 1):
        for index in range(batches):
            batch = datums[index * batch_size:(index + 1) * batch_size]
            output = training.forward_backward(data=batch, loss_fn="cross_entropy").result()
            training.optim_step(trio.AdamParams(learning_rate=learning_rate)).result()
            history.append({"epoch": epoch, "batch": index + 1, "records": len(batch),
                            "metrics": output.metrics})
            print("[train] epoch=%d batch=%d/%d %s" % (epoch, index + 1, batches, output.metrics),
                  flush=True)
    weights = training.save_weights_for_sampler(name=run_id).result()
    elapsed = time.time() - started
    result = {"status": "trained", "run_id": run_id, "trio_path": weights.path,
              "model": cfg.llm.pytrio_model, "rank": rank, "epochs": epochs,
              "records": len(records), "system_prompt": catalog(cfg).load()["version"],
              "elapsed_seconds": round(elapsed, 1), "history": history}
    (out_dir / "runs.jsonl").open("a", encoding="utf-8").write(json.dumps(result, ensure_ascii=False) + "\n")
    try:
        ledger.charge(gpu_minutes=elapsed / 60.0, reason="decision-model:%s" % run_id)
    except Exception as exc:  # 已花掉的时间必须可见：记不进账本时明确告警，不吞
        print("[budget] 记账失败（本次 %.1f 分钟未入账）：%s" % (elapsed / 60.0, exc), flush=True)
    return result


def evaluate_decision_model(cfg, trio_path, records, limit=None):
    """在留出记录上评测：accuracy（failure 计为错）、混淆、gold 候选平均 logprob。"""
    service = _client(cfg)
    sampling = service.create_sampling_client(base_model=cfg.llm.pytrio_model, model_path=trio_path)
    module = catalog(cfg)
    encoder = DecisionEncoder(sampling.get_tokenizer(), module.load()["text"], module)
    picked = records if limit is None else records[:limit]
    confusion, correct, gold_logprobs, failures = Counter(), 0, [], 0
    for record in picked:
        choice = decide(sampling, encoder, record["observation"])
        gold = record["gold_action"]
        if not choice["action"]:
            failures += 1
            continue
        confusion["%s->%s" % (gold, choice["action"])] += 1
        correct += choice["action"] == gold
        gold_logprobs.append(choice["scores"].get(gold, float("-inf")))
    return {"records": len(picked), "failures": failures,
            "accuracy": round(correct / len(picked), 4) if picked else None,
            "confusion": dict(confusion),
            "mean_gold_logprob": round(sum(gold_logprobs) / len(gold_logprobs), 4) if gold_logprobs else None}
