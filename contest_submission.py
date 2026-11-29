"""Official workspace-v2 submission for the A/B/C CPU baseline tasks."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from datetime import datetime, timezone

import numpy as np

from baselines.data import read_dataset
from baselines.model import Model
from baselines.predict import predict_batch_outputs
from baselines.train import metrics, train_run
from baselines.widen import epoch_cost, expand_hidden, hidden_options

TASKS = ("classification", "regression")
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
ROOT = Path(__file__).resolve().parent
EXPECTED_METRICS = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
# 策略空间：每轮 agent 先定试验方案，训练拿到候选的公开指标后再定取舍。
# 范围依据 outputs/space_probe 的公开验证曲线（lr × 累计 epoch）与配方对照。
ALLOWED = {
    "A": {"epochs": (2, 4, 8, 12, 16, 20, 24, 28), "learning_rate": (0.0005, 0.001, 0.002), "batch_size": (64, 128, 256)},
    "B": {"epochs": (1, 2, 4, 8, 12, 16), "learning_rate": (0.001, 0.003, 0.005), "batch_size": (64, 128, 256),
          "target_cap": (300, 400, 500), "group_balanced": (False, True)},
    "C": {"epochs": (2, 4, 8, 12, 16, 20), "learning_rate": (0.001, 0.002, 0.003), "batch_size": (128, 256, 512)},
}
# A 线可选：六个类各乘一个系数（顺序同 classes），乘在按频数算的均衡权重上；全 1 即固定配方。
# 只放开“单类加倍/减半”这 12 组，便于离线基准逐组实测。公开验证对照里，在均衡之上手动调权重
# 没有稳定收益；把任一类放大到 4 倍以上（旧版把乙醛设为 6.0）会让乙醇类崩塌。
CLASS_WEIGHT_FACTOR = tuple([1.0 if index != target else factor for index in range(6)]
                            for target in range(6) for factor in (0.5, 2.0))
# 轮内选公开验证最优的 epoch，还是保留末轮。
SELECTION = ("best", "last")
DEFAULTS = {
    "A": {"epochs": 16, "learning_rate": 0.001, "batch_size": 128, "selection": "best"},
    "B": {"epochs": 4, "learning_rate": 0.001, "batch_size": 128, "selection": "best", "target_cap": 400,
          "group_balanced": True},
    "C": {"epochs": 8, "learning_rate": 0.001, "batch_size": 256, "selection": "best"},
}
# 每轮资源预算：试验条数与“按宽度折算的 epoch 总量”，限制轮内搜索的计算开销。
BUDGET = {"A": {"max_trials": 4, "max_epoch_cost": 64}, "B": {"max_trials": 4, "max_epoch_cost": 32},
          "C": {"max_trials": 3, "max_epoch_cost": 30}}
# 换父产物的最小增益、代理 guard 等自动闸门已移除；只保留输出格式与参数范围校验。
# 每条线的固定配方：A 去掉整体响应幅值（传感器老化/浓度都会缩放它）并做类别均衡；
# B 训练目标截顶（公开验证集被长寿命轴承主导，隐藏轴承寿命未知）；C 按工况归一化传感器。
RECIPE = {"A": {"input_transform": "l2", "balanced": True},
          "B": {"input_transform": "none"}, "C": {"input_transform": "regime"}}


def _profile(key):
    path = ROOT / "baselines" / "configs" / (key + ".json")
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("profile") != key or config.get("task") not in TASKS:
        raise ValueError("dataset and baseline profile do not match")
    return config


def _parent_checkpoint(rnd):
    descriptor = getattr(rnd.parent, "descriptor", None) or {}
    paths = list(descriptor.get("checkpoint_paths")
                 or getattr(rnd.parent, "checkpoint_paths", None)
                 or [])
    name = "checkpoint.npz" if "checkpoint.npz" in paths else paths[0] if len(paths) == 1 else None
    if name is None:
        raise ValueError("parent must declare checkpoint.npz or exactly one checkpoint")
    return rnd.parent.path(name)


def _metric_spec(rnd):
    metric = rnd.task.get("metric") or EXPECTED_METRICS[rnd.dataset_key]
    direction = rnd.task.get("metric_direction") or ("higher" if metric == "macro_f1" else "lower")
    return metric, direction


def _target_summary(config, train, validation):
    if config["task"] == "classification":
        return {
            "train_class_counts": {label: int(np.sum(train["y"] == index)) for index, label in enumerate(config["classes"])},
            "validation_class_counts": {label: int(np.sum(validation["y"] == index)) for index, label in enumerate(config["classes"])},
        }
    return {
        "train_target": {name: float(value) for name, value in (
            ("mean", train["y"].mean()), ("std", train["y"].std()),
            ("min", train["y"].min()), ("max", train["y"].max()))},
        "validation_target": {name: float(value) for name, value in (
            ("mean", validation["y"].mean()), ("std", validation["y"].std()),
            ("min", validation["y"].min()), ("max", validation["y"].max()))},
    }


def _load_public(rnd, config, cache_dir=None):
    """Parse the public train/validation files once per round; every later consumer reuses the result.

    cache_dir 给定时启用落盘缓存（键=数据内容指纹）：第二轮起直接读回解析好的矩阵，
    与逐行解析逐位一致；缓存放在 state_workspace 恢复目录内，随平台原生状态跨轮保留。
    """
    train = read_dataset(rnd.data.train_path, config["task"], config["classes"], cache_dir=cache_dir)
    validation = read_dataset(rnd.data.validation_path, config["task"], config["classes"], train["paths"],
                              cache_dir=cache_dir)
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    return train, validation


def _public_summary(rnd, config, datasets):
    train, validation = datasets
    scale = train["x"].std(axis=0)
    scale[scale < 1e-12] = 1
    shifts = (validation["x"].mean(axis=0) - train["x"].mean(axis=0)) / scale
    parent_path = _parent_checkpoint(rnd)
    parent = Model.load(parent_path)
    local_parent_validation = metrics(parent, validation)
    steps = int(parent.meta.get("steps") or 0)
    batch = int(parent.meta.get("batch_size") or config.get("batch_size") or 128)
    steps_per_epoch = max(1, int(math.ceil(len(train["ids"]) / float(batch))))
    summary = {
        "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
        "feature_count": len(train["paths"]), "train_sha256": train["sha256"],
        "validation_sha256": validation["sha256"],
        "drift": {"mean_abs_standardized_mean_shift": float(np.mean(np.abs(shifts))),
                  "max_abs_standardized_mean_shift": float(np.max(np.abs(shifts)))},
        "local_parent_validation": local_parent_validation,
        "parent_training": {"steps": steps, "batch_size": batch,
                            "epochs_equivalent": round(steps / float(steps_per_epoch), 1)},
        **_target_summary(config, train, validation),
    }
    return parent_path, parent.meta["seed"], summary


# 离线知识检索：语料在镜像 /app/knowledge_base 内，比赛时只读本地文件，不联网。
_TASK_QUERY = {
    "A": "gas sensor array drift compensation batch calibration electronic nose classification",
    "B": "rolling bearing vibration remaining useful life degradation trend regression",
    "C": "turbofan engine C-MAPSS remaining useful life sensor degradation regression",
}
_METHOD_QUERY = "fine tuning pretrained checkpoint learning rate epochs batch size stability"
_KB = None
_KB_LOADED = False


def _knowledge_base():
    global _KB, _KB_LOADED
    if not _KB_LOADED:
        _KB_LOADED = True
        try:
            from knowledge_base.retriever import KnowledgeBase

            _KB = KnowledgeBase.load(ROOT / "knowledge_base")
        except Exception:
            _KB = None
    return _KB


def _retrieval_query(key, summary):
    parts = [_TASK_QUERY[key], _METHOD_QUERY]
    drift = float((summary.get("drift") or {}).get("max_abs_standardized_mean_shift") or 0.0)
    if drift >= 0.5:
        parts.append("covariate shift distribution change domain adaptation")
    if key == "A":
        parts.append("class imbalance macro f1")
    return " ".join(parts)


def _reference_notes(key, summary):
    """返回 (证据片段, 检索元信息)。任何异常都退化为空，绝不影响提交。"""
    kb = _knowledge_base()
    if kb is None:
        return [], {}
    query = _retrieval_query(key, summary)
    try:
        notes = kb.notes(query, k=3, task=key, max_chars=1100)
        meta = {"query": query, "digest": kb.digest(), "sources": [note["source"] for note in notes]}
        return notes, meta
    except Exception:
        return [], {}


def compose_prompt(text, manifest):
    """把注册表锁定的内核拼在版本正文前面；内核缺失、被改或与登记 sha 不一致都直接失败。

    内核（输出协议与字段、每线超参空间与值域、规则红线、十轮闭环与回退）不可改，只存在于注册表，
    版本文件里出现内核标记即视为试图改内核。
    """
    kernel = (manifest or {}).get("kernel") or {}
    body = kernel.get("text") or ""
    if not body:
        raise ValueError("submission prompt registry has no kernel block")
    digest = "sha256:" + hashlib.sha256(body.encode("utf-8")).hexdigest()
    if digest != kernel.get("sha256"):
        raise ValueError("submission prompt kernel drifted from registry")
    return body.rstrip("\n") + "\n\n" + text


def _submission_prompt(key):
    """读取本数据线官方提交通道的 active 策略提示词（prompts/submission/<key>/，三线各一份注册表）。

    缺目录、注册表不是这条线、版本漂移或文件被改都直接失败，不回退到别的线。
    """
    if key not in EXPECTED_METRICS:
        raise ValueError("unknown dataset key: %r" % key)
    root = ROOT / "prompts" / "submission" / key
    if not root.is_dir():
        raise ValueError("missing submission prompt directory for line %s: %s" % (key, root))
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("format") != "harness.prompt-registry.v1" or manifest.get("channel") != "submission"
            or manifest.get("line") != key):
        raise ValueError("invalid submission prompt registry for line %s" % key)
    version = manifest.get("active")
    entry = (manifest.get("versions") or {}).get(version)
    if not isinstance(entry, dict) or Path(entry.get("file", "")).name != entry.get("file"):
        raise ValueError("active submission prompt is not registered")
    raw = (root / entry["file"]).read_bytes()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    if digest != entry.get("sha256"):
        raise ValueError("submission prompt drifted from registry: %s" % version)
    return {"version": version, "sha256": digest, "text": compose_prompt(raw.decode("utf-8"), manifest)}


def _json_object(text):
    """从回复文本中取一个完整 JSON 对象：整体能 loads 最好，否则从第一个 "{" 抽出首个完整对象。

    平台上游模型会在 JSON 前后写推理/说明文字（1.5 试运行 60 次调用全部用满 512 输出 token，
    即回复在 token 上限处被截断）；前后缀文字一律容忍，截断的 JSON 仍解析失败（由重问/回退接管）。
    """
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except (json.JSONDecodeError, TypeError):
        pass
    if not isinstance(text, str) or "{" not in text:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


def _field(space, name, value):
    """取一个字段并校验类型与取值范围；不做缺省补齐，也不裁剪到最近的合法值。"""
    candidate = value[name]
    allowed = space[name]
    default = allowed[0]
    if type(candidate) is not type(default) or candidate not in allowed:
        raise ValueError("parameter %s=%r outside allowed %r" % (name, candidate, allowed))
    return candidate


def _sample_groups(key, ids):
    """回归按分组均衡的组：B 取轴承，只依赖公开样本 ID 的最后一段之前的部分。"""
    return [name.rsplit("_", 1)[0] for name in ids]


def _earlier_artifacts(rnd):
    """本数据集里除父产物以外的产物标识；平台允许在 finish 时选回其中任意一个。"""
    parent_id = getattr(rnd.parent, "artifact_id", None)
    seen, items = set(), []
    for item in getattr(rnd, "artifacts", None) or []:
        identifier = item.get("artifact_id") if isinstance(item, dict) else None
        if isinstance(identifier, str) and identifier and identifier not in seen:
            seen.add(identifier)
            items.append(identifier)
    return [identifier for identifier in items if identifier != parent_id], parent_id


def _extras(key, parent, trial):
    """可选字段：hidden（扩宽）；A 线另有 class_weight_factor。"""
    extra = {}
    if "hidden" in trial:
        if type(trial["hidden"]) is not int or trial["hidden"] not in hidden_options(parent):
            raise ValueError("hidden=%r outside allowed %r" % (trial["hidden"], hidden_options(parent)))
        extra["hidden"] = trial["hidden"]
    if "class_weight_factor" in trial:
        factors = trial["class_weight_factor"]
        ones = [1.0] * len(factors) if isinstance(factors, list) else None
        if (key != "A" or ones is None or len(factors) != len(parent.meta["classes"])
                or any(type(v) not in (int, float) for v in factors)
                or not (factors == ones or any(factors == list(option) for option in CLASS_WEIGHT_FACTOR))):
            raise ValueError("class_weight_factor must be one of the %d listed vectors" % len(CLASS_WEIGHT_FACTOR))
        if factors != ones:   # 全 1 等同固定配方，按没填处理
            extra["class_weight_factor"] = factors
    return extra


def _optional_fields(key):
    return {"hidden", "class_weight_factor"} if key == "A" else {"hidden"}


def _plan(text, key, parent, selectable):
    """校验方案回复：skip 直接给出取舍；train 给出 1..max_trials 条试验，且总开销不超预算。"""
    value = _json_object(text)
    if value is None:
        raise ValueError("model reply is not a single JSON object")
    action = value.get("action")
    if action == "skip":
        if set(value) != {"action", "select"} or value["select"] not in selectable:
            raise ValueError("skip needs select in %r" % (selectable,))
        return {"action": "skip", "select": value["select"]}
    if action != "train" or set(value) != {"action", "trials"}:
        raise ValueError("plan must be action=skip|train with the documented fields")
    space = {**ALLOWED[key], "selection": SELECTION}
    trials, cost = [], 0.0
    if not isinstance(value["trials"], list) or not 1 <= len(value["trials"]) <= BUDGET[key]["max_trials"]:
        raise ValueError("trials must list 1..%d entries" % BUDGET[key]["max_trials"])
    for trial in value["trials"]:
        if not isinstance(trial, dict) or not set(DEFAULTS[key]) <= set(trial) <= set(DEFAULTS[key]) | _optional_fields(key):
            raise ValueError("trial fields mismatch: %r" % (sorted(trial) if isinstance(trial, dict) else trial,))
        clean = {name: _field(space, name, trial) for name in DEFAULTS[key]}
        clean.update(_extras(key, parent, trial))
        trials.append(clean)
        cost += epoch_cost(clean["epochs"], parent.meta["hidden"], clean.get("hidden", parent.meta["hidden"]))
    if cost > BUDGET[key]["max_epoch_cost"]:
        raise ValueError("trials cost %.1f exceeds the round budget %d" % (cost, BUDGET[key]["max_epoch_cost"]))
    return {"action": "train", "trials": trials}


def _selection(text, options):
    """校验取舍回复：只能从代码给出的选项里选一个。"""
    value = _json_object(text)
    if value is None or set(value) != {"select"} or value["select"] not in options:
        raise ValueError("select must be one of %r" % (options,))
    return value["select"]


def _official_metric(summary, metric):
    if not isinstance(summary, dict):
        return None
    values = summary.get("metrics", summary)
    if not isinstance(values, dict):
        return None
    value = values.get(metric)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _copy_sources(candidate, key):
    names = sorted(p.relative_to(ROOT / "baselines").as_posix() for p in (ROOT / "baselines").glob("*.py"))
    names.append("configs/" + key + ".json")
    for name in names:
        destination = candidate / "baselines" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "baselines" / name, destination)
    shutil.copyfile(Path(__file__), candidate / "contest_submission.py")
    return ["baselines/" + name for name in names] + ["contest_submission.py"]


def _format_metric(value):
    return "missing" if value is None else format(value, ".12g")


# 实验账本：每轮提交结果追加到 state 工作区的 experiments.jsonl（随 rounds.jsonl 一起 save_state）。
# 只记录、不参与选择；自进化按它判断是否需要重跑。
LEDGER_NAME = "experiments.jsonl"
LEDGER_STAGE = "submission_round"
LEDGER_VIEW = ("round_index", "metric", "direction", "action", "trials", "adopted", "agent_select", "selected_artifact_id",
               "parent_metric", "candidate_metric", "platform_delta", "prompt_version")


PLAN_CONTRACT = ("只回复一个JSON对象。两种写法：{\"action\":\"train\",\"trials\":[...]}，trials 为 1..%d 条试验，"
                 "每条字段为 %s，可选 hidden（扩宽并迁入旧权重）%s，取值必须落在 policy_space.trial_fields 或对应可选项内，"
                 "总 epoch 开销不得超过 max_epoch_cost；或 {\"action\":\"skip\",\"select\":<选项>}，"
                 "本轮不训练，直接保留指定产物。")
SELECT_CONTRACT = "只回复一个JSON对象：{\"select\":<选项>}，只能从 options 里选一个。"


def _plan_request(prompt_text, *, key, round_index, task, metric, direction, parent, parent_id, public_data,
                  platform_parent_metric, parent_metric, earlier, history_brief, reference_notes, ledger_outcomes,
                  ledger_rows):
    """第一次调用：定本轮方案。策略正文可版本化进化；输出契约固定在这里。

    数据指纹比对在代码里完成：哈希原文不进提示词，模型只看 data_seen_rounds（与本轮数据
    完全相同的早前轮次）——同批数据再现且账本无收益才该 skip，新 stage 增量到达必须排试验。
    不拼 reference_notes（③ 撤出 plan 请求）：离线检索片段与策略空间可能冲突（如「batch=1 最优」）
    干扰 plan 决策；检索证据仍随候选产物固化（_copy_sources）并记进 decision.json 的 knowledge
    与实验账本的 knowledge_sources/knowledge_digest（事件循环 run 体系 v11 口径）。
    """
    fingerprint = (public_data.get("train_sha256"), public_data.get("validation_sha256"))
    data_seen_rounds = [row.get("round_index") for row in ledger_rows
                        if row.get("stage") == LEDGER_STAGE and row.get("dataset_key") == key
                        and (row.get("train_sha256"), row.get("validation_sha256")) == fingerprint]
    public_view = {name: value for name, value in public_data.items()
                   if name not in ("train_sha256", "validation_sha256")}
    public_view["data_seen_rounds"] = data_seen_rounds
    space = {name: list(values) for name, values in ALLOWED[key].items()}
    space["selection"] = list(SELECTION)
    optional = {"hidden": hidden_options(parent)}
    if key == "A":
        optional["class_weight_factor"] = {"options": [list(option) for option in CLASS_WEIGHT_FACTOR],
                                           "classes": parent.meta["classes"],
                                           "meaning": "只能原样取 options 里的一组：乘在按频数算的均衡权重上，只放开单类加倍或减半"}
    return {
        "phase": "plan",
        "instruction": (prompt_text.strip() + "\n" + PLAN_CONTRACT % (
            BUDGET[key]["max_trials"], "、".join(DEFAULTS[key]), "、class_weight_factor" if key == "A" else "")),
        "dataset_key": key, "round_index": round_index, "task": task,
        "metric": metric, "metric_direction": direction,
        "policy_space": {"trial_fields": space, **optional, **BUDGET[key],
                         "epoch_cost": "epochs × hidden ÷ 父模型 hidden，各试验相加",
                         "skip_select": ["parent"] + earlier},
        "parent": {"artifact_id": parent_id, "hidden": parent.meta["hidden"], "epochs": parent.meta["epochs"],
                   "steps": parent.meta["steps"], "local_public_metric": parent_metric},
        "platform_parent_metric": platform_parent_metric,
        "earlier_artifacts": earlier, "recent_history": history_brief, "ledger_outcomes": ledger_outcomes,
        "public_data": public_view,
    }


def _select_request(*, key, round_index, metric, direction, parent_id, parent_metric, trials, earlier, options):
    """第二次调用：训练之后、提交之前，拿着每个候选的公开指标决定取舍。"""
    return {
        "phase": "select", "instruction": SELECT_CONTRACT,
        "dataset_key": key, "round_index": round_index,
        "metric": metric, "metric_direction": direction,
        "parent": {"artifact_id": parent_id, "local_public_metric": parent_metric},
        "trials": trials, "earlier_artifacts": earlier, "options": options,
        "note": "trials 里的 metric 在公开验证集上本地测得，与平台返回的公开标量同源同值。",
    }


class ReplyInvalid(ValueError):
    """模型回复重问后仍不合约：携带全部回执，供调用方回退时引用真实模型调用（不丢 call_id）。"""

    def __init__(self, error, receipts):
        super().__init__(str(error))
        self.receipts = list(receipts)


def _ask_validated(model_call, request, validate, max_tokens):
    """问一次并校验回复；不合约时把报错附在对话后重问一次，仍不合约就抛 ReplyInvalid（带全部回执）。

    model_call(messages, max_tokens, temperature) 返回带 text 的回执。返回 (全部回执, 校验结果)。
    """
    messages = [{"role": "user", "content": json.dumps(request, ensure_ascii=False, sort_keys=True)}]
    receipts = []
    # 关思维链：平台上游是思考型千问（1.5 试运行 60 次调用全部用满 512 输出 token——长思考先耗尽
    # token 限额、JSON 尾部被截）。SDK round.model 白名单原生支持 enable_thinking（协议官方字段），
    # 传 False 让上游跳过思考直接产出正文。想临时关此行为设 CONTEST_OMIT_THINKING=1。
    ask_options = {"max_tokens": max_tokens}
    if not os.environ.get("CONTEST_OMIT_THINKING"):
        ask_options["enable_thinking"] = False
    # CONTEST_OMIT_TEMPERATURE=1 时不传 temperature（走上游默认值）：平台网关曾把带 temperature=0 的
    # 合法请求以上游 HTTP 400 拒绝（运行 8b2d6813，三线第 1 轮同时被拒）；官方文档允许 temperature=0，
    # 此开关只为平台侧二分定位，不改变本地直连的确定性口径。
    if not os.environ.get("CONTEST_OMIT_TEMPERATURE"):
        ask_options["temperature"] = 0
    for attempt in (1, 2):
        receipt = model_call(messages, **ask_options)
        receipts.append(receipt)
        try:
            return receipts, validate(receipt.text)
        except ValueError as error:
            if attempt == 2:
                raise ReplyInvalid(error, receipts) from error
            # 网关兼容：OpenAI 兼容接口把 content 为空且无 tool_calls 的 assistant 消息发回会 400
            # （message content is required）。模型退化回复空文本时给占位符，保持
            # user/assistant/user 交替且 content 非空；非空回复仍原样回传供模型纠错。
            reply = receipt.text if receipt.text and receipt.text.strip() else "(上一条回复为空)"
            messages += [{"role": "assistant", "content": reply},
                         {"role": "user", "content": json.dumps(
                             {"invalid_reply_error": str(error), "instruction": request["instruction"],
                              "requirement": "上一条回复无法通过校验。只回复一个满足 instruction 的 JSON 对象，不要解释，不要 Markdown 代码块。"},
                             ensure_ascii=False)}]


def _ledger_rows(state):
    path = Path(state) / LEDGER_NAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _ledger_outcomes(rows, dataset_key, limit=5):
    """本线最近几轮的提交结局（都是平台已回过的公开标量），给 agent 作参考。"""
    view = [{key: row.get(key) for key in LEDGER_VIEW} for row in rows
            if row.get("stage") == LEDGER_STAGE and row.get("dataset_key") == dataset_key]
    return view[-limit:]


def _consecutive_degenerate(rows, dataset_key, current_degenerate):
    """本线连续退化轮数：从最近一条往前数 decision_status=回退 的连续行，当前轮也退化时 +1。

    只统计本线的行（其他线的行不计数也不打断）；遇到非退化行即停。
    结果写进账本与 selection：连续多轮退化在运行记录里单独可见，不被逐轮"正常回退"的叙述淹没。
    """
    streak = 0
    for row in reversed([r for r in rows
                         if r.get("stage") == LEDGER_STAGE and r.get("dataset_key") == dataset_key]):
        if row.get("decision_status") == "model_reply_invalid_fallback":
            streak += 1
        else:
            break
    return streak + (1 if current_degenerate else 0)


def _recipe_for(key, trial, datasets):
    """一条试验的完整配方：本线固定配方，加上该试验自选的截顶与分组均衡。"""
    recipe = dict(RECIPE[key])
    groups = None
    if "target_cap" in trial:
        recipe["target_cap"] = trial["target_cap"]
    if trial.get("group_balanced"):
        recipe["balanced"] = True
        groups = _sample_groups(key, datasets[0]["ids"])
    if "class_weight_factor" in trial:
        recipe["class_weight_factor"] = trial["class_weight_factor"]
    return recipe, groups


def _run_trial(index, trial, rnd, key, metric, config, datasets, parent, parent_path, work):
    """从同一个父检查点独立训练一条试验；扩宽时先迁入旧权重，再按新宽度续训。"""
    return _execute_trial(index, trial, key, metric, config, datasets, parent, parent_path, work,
                          rnd.data.train_path, rnd.data.validation_path, rnd.round_index)


def _execute_trial(index, trial, key, metric, config, datasets, parent, parent_path, work,
                    train_path, validation_path, round_index):
    """试验执行主体：串行路径与并行 worker 共用，保证两条路径逐位一致。"""
    hidden = trial.get("hidden", parent.meta["hidden"])
    resume, migration = parent_path, None
    profile = ROOT / "baselines" / "configs" / (key + ".json")
    if "hidden" in trial:
        resume = work / "expanded" / ("trial-%d.npz" % index)
        migration = expand_hidden(parent, hidden, resume)
        profile = work / "expanded" / ("profile-%d.json" % index)
        profile.write_text(json.dumps(dict(config, hidden=hidden), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    recipe, groups = _recipe_for(key, trial, datasets)
    output = work / "trials" / ("trial-%d" % index)
    report = train_run(str(profile), train_path, validation_path, output, resume=resume,
                       epochs=trial["epochs"], learning_rate=trial["learning_rate"], batch_size=trial["batch_size"],
                       stage_id="round-%d-trial-%d" % (round_index, index), selection=trial["selection"],
                       datasets=datasets, recipe=recipe, sample_groups=groups)
    return {"index": index, "config": trial, "metric": report["validation_after"][metric], "recipe": recipe,
            "output": str(output), "weight_migration": migration, "training_seconds": report["training_seconds"],
            "initial_epochs": report["initial_epochs"], "final_epochs": report["final_epochs"],
            "checkpoint_sha256": report["checkpoint_sha256"]}


def _parallel_trials():
    """CONTEST_PARALLEL_TRIALS>0 时轮内多条试验用进程池并行执行（每进程单线程 BLAS，各占一核）。
    本地缺省不开启（串行口径不变）；平台镜像设 1，沙箱多核时多条独立试验的墙钟时间按试验数折叠。"""
    try:
        return int(os.environ.get("CONTEST_PARALLEL_TRIALS", "0") or 0)
    except ValueError:
        return 0


def _trial_worker(payload):
    """并行子进程入口：自加载数据（走落盘缓存）与父模型后执行同一段试验主体。
    输入全是标量/路径（可 pickle），返回值与串行路径逐位一致（单线程 BLAS 的确定性计算）。"""
    index, trial, key, metric, config, round_index, train_path, validation_path, parent_path, work, cache_dir = payload
    train = read_dataset(train_path, config["task"], config["classes"], cache_dir=cache_dir)
    validation = read_dataset(validation_path, config["task"], config["classes"], train["paths"], cache_dir=cache_dir)
    parent = Model.load(parent_path)
    return _execute_trial(index, trial, key, metric, config, (train, validation), parent, parent_path,
                          Path(work), train_path, validation_path, round_index)


def _forced_skip_reason(plan, ledger_rows, key, fingerprint, degenerate):
    """1.12 判据下沉：skip 的合法性由代码校验，不再赌模型服从提示词判据。

    1.11 正式评测里提示词判据「同批数据再现（无收益才 skip）」被模型读成「同批→可 skip」——
    B 线 10 轮 skip 6 次、公开 681 只爬到 522 即停（1.8 无判据版同剧本每轮排试验爬到 hidden
    165），事件循环体系（同款判据段）在真实平台 B 剧本上同构复现——temperature=0 下的确定性
    后果。允许 skip 的唯一条件：本轮数据此前出现过（同批），且同批最近一次排试验没有产出采纳
    （=已证无收益）。返回 None 表示 skip 合法；返回原因字符串表示 skip 须改判 train：
      new_data_must_train   新 stage 增量到达（指纹无历史）——必须排试验；
      batch_still_improving 同批最近一次排试验仍有收益——照常续训。
    degenerate（模型回复两次不合约的回退保险）不参与判定，保持原回退语义。
    """
    if plan["action"] != "skip" or degenerate is not None:
        return None
    batch_rows = [row for row in ledger_rows
                  if row.get("stage") == LEDGER_STAGE and row.get("dataset_key") == key
                  and (row.get("train_sha256"), row.get("validation_sha256")) == fingerprint]
    last_batch_train = next((row for row in reversed(batch_rows) if row.get("action") == "train"), None)
    if batch_rows and last_batch_train is not None and last_batch_train.get("adopted") is None:
        return None
    return "new_data_must_train" if not batch_rows else "batch_still_improving"


def train(rnd):
    config = _profile(rnd.dataset_key)
    key = rnd.dataset_key
    task = rnd.task.get("task")
    metric, direction = _metric_spec(rnd)
    if task != config["task"] or metric != EXPECTED_METRICS[key]:
        raise ValueError("task contract does not match the frozen A/B/C profile")
    history = rnd.history()
    work = Path(
        os.environ.get("CONTEST_WORKSPACE")
        or getattr(rnd, "work", None)
        or os.environ.get("CONTEST_WORK", "/workspace")
    )
    work.mkdir(parents=True, exist_ok=True)
    # 平台先恢复上一轮保存的状态：账本里的历史结局从这里读，本轮结局稍后追加回去。
    state = Path(rnd.state_workspace(str(work / "state")))
    ledger_rows = _ledger_rows(state)
    ledger_outcomes = _ledger_outcomes(ledger_rows, key)
    datasets = _load_public(rnd, config, cache_dir=str(state / "data_cache"))
    parent_path, seed, data_summary = _public_summary(rnd, config, datasets)
    parent = Model.load(parent_path)
    # 本地公开验证指标与平台返回的公开标量同源同值，训练前后都能直接拿来比较。
    parent_metric = data_summary["local_parent_validation"][metric]
    platform_parent_metric = _official_metric((getattr(rnd, "frame", None) or {}).get("current_validation"), metric)
    earlier, parent_id = _earlier_artifacts(rnd)
    history_brief = [{name: item[name] for name in ("id", "round_index", "selected_artifact_id") if name in item}
                     for item in history[-5:]]
    reference_notes, knowledge_meta = _reference_notes(key, data_summary)
    prompt = _submission_prompt(key)
    provenance = {"prompt_channel": "submission", "prompt_version": prompt["version"], "prompt_sha256": prompt["sha256"]}

    def ask(request, validate):
        # 输出 token 上限：平台无硬限，我们自己 512 封顶太小（1.5 试运行 60 次调用全部在 512 处截断，
        # 模型先写推理再写 JSON，JSON 没写完就被截）——放宽到 4096，rnd.max_output_tokens 仍为准。
        return _ask_validated(rnd.model, request, validate, min(4096, rnd.max_output_tokens))

    # 第一次调用：训练之前定方案（跳过，或本轮要试哪几组配置）。
    # 退化回复保险：两次不合约不再让整轮崩溃（平台模型曾整轮只回空文本，见试运行 47f4d3e9），
    # 本轮回退保留父产物、回复原文记入账本，下一轮照常再试；重试语义不因此改变。
    degenerate = None
    try:
        plan_receipts, plan = ask(_plan_request(
            prompt["text"], key=key, round_index=rnd.round_index, task=task, metric=metric, direction=direction,
            parent=parent, parent_id=parent_id, public_data=data_summary, platform_parent_metric=platform_parent_metric,
            parent_metric=parent_metric, earlier=earlier, history_brief=history_brief,
            reference_notes=reference_notes, ledger_outcomes=ledger_outcomes, ledger_rows=ledger_rows),
            lambda text: _plan(text, key, parent, ["parent"] + earlier))
    except ReplyInvalid as failure:
        plan_receipts, plan = failure.receipts, {"action": "skip", "select": "parent"}
        degenerate = failure.receipts[-1].text
    plan_receipt = plan_receipts[-1]
    # 判据下沉（1.12 硬规则）：允许 skip 的唯一条件见 _forced_skip_reason docstring；不满足的 skip
    # 一律改判 train，按本线默认配方排一组。模型回复退化（degenerate）的回退保险不受此规则影响。
    fingerprint = (data_summary["train_sha256"], data_summary["validation_sha256"])
    forced_reason = _forced_skip_reason(plan, ledger_rows, key, fingerprint, degenerate)
    if forced_reason:
        plan = {"action": "train", "trials": [dict(DEFAULTS[key])]}
    call_ids = [receipt.call_id for receipt in plan_receipts]
    trials, select_receipt = [], None
    choice = plan.get("select")
    if plan["action"] == "train":
        parallel = _parallel_trials()
        if parallel and len(plan["trials"]) > 1:
            import multiprocessing
            payloads = [(index, trial, key, metric, config, rnd.round_index, rnd.data.train_path,
                         rnd.data.validation_path, str(parent_path), str(work), str(state / "data_cache"))
                        for index, trial in enumerate(plan["trials"], start=1)]
            # 每条试验一个子进程（上限 8）。用 fork 上下文：Linux 平台天然支持、子进程写时复制共享已加载
            # 数据、且无 spawn 的 __main__ 重入约束；fork 不可用的环境回退串行，行为不变。
            # 子进程读同一份父检查点、各自独立续训，结果与串行逐位一致（单线程 BLAS 的确定性计算）。
            try:
                context = multiprocessing.get_context("fork")
            except ValueError:
                context = None
            workers = min(len(payloads), parallel, 8)
            if context is not None:
                with context.Pool(workers) as pool:
                    trials = pool.map(_trial_worker, payloads)
            else:
                trials = []
                for index, trial in enumerate(plan["trials"], start=1):
                    trials.append(_run_trial(index, trial, rnd, key, metric, config, datasets, parent, parent_path, work))
        else:
            trials = []
            for index, trial in enumerate(plan["trials"], start=1):
                trials.append(_run_trial(index, trial, rnd, key, metric, config, datasets, parent, parent_path, work))
        options = ["parent"] + ["trial:%d" % item["index"] for item in trials] + earlier
        # 第二次调用：训练之后、提交之前，看着每个候选的公开指标决定取舍。
        # 取舍回复两次不合约同样不崩溃：回退保留父产物（已训的试验本轮不采用），原文记入账本。
        try:
            select_receipts, choice = ask(_select_request(
                key=key, round_index=rnd.round_index, metric=metric, direction=direction, parent_id=parent_id,
                parent_metric=parent_metric,
                trials=[{name: item[name] for name in ("index", "config", "metric", "training_seconds")} for item in trials],
                earlier=earlier, options=options), lambda text: _selection(text, options))
        except ReplyInvalid as failure:
            select_receipts, choice = failure.receipts, "parent"
            degenerate = degenerate if degenerate is not None else failure.receipts[-1].text
        select_receipt = select_receipts[-1]
        call_ids.extend(receipt.call_id for receipt in select_receipts)
    reasks = len(call_ids) - (2 if trials else 1)
    degenerate_streak = _consecutive_degenerate(ledger_rows, key, degenerate is not None)
    chosen = next((item for item in trials if choice == "trial:%d" % item["index"]), None)
    status = "agent_candidate" if chosen else "agent_rollback" if choice == "parent" else "agent_restore_earlier"
    trial_view = [{name: item[name] for name in ("index", "config", "metric", "weight_migration", "training_seconds")}
                  for item in trials]
    if chosen:
        hypothesis = ("在完整保留父模型状态的前提下，按本线配方安排 %d 组试验，并由 agent 在训练后依据候选的公开指标采用试验 %d。"
                      % (len(trials), chosen["index"]))
        change_summary = ("从父检查点续训并采用试验 %d：%s；本轮共试 %d 组；配方=%s；agent_select=%s；离线检索证据=%d 条。" % (
            chosen["index"], json.dumps(chosen["config"], sort_keys=True), len(trials),
            json.dumps(chosen["recipe"], sort_keys=True), choice, len(reference_notes)))
    elif trials:
        hypothesis = "按本线配方安排 %d 组试验，agent 在训练后依据候选的公开指标判定全部不采用。" % len(trials)
        change_summary = "本轮试了 %d 组均未采用；agent_select=%s。" % (len(trials), choice)
    else:
        hypothesis = "本轮不训练，直接保留 agent 指定的已有产物。"
        change_summary = "本轮跳过训练；agent_select=%s。" % choice
    if degenerate is not None:
        hypothesis = "模型回复两次未通过输出协议校验，本轮不采用任何新产物，回退保留父产物，下一轮照常重试。"
        change_summary = "模型退化回复两次不合约，本轮回退（agent_select=%s）；回复原文摘录记入实验账本。" % choice
    decision_status = "model_reply_invalid_fallback" if degenerate is not None else "model_json_validated"
    configuration = {
        "dataset_key": key, "task": task, "metric": metric, "action": plan["action"],
        "trials": trial_view, "adopted_trial": chosen["index"] if chosen else None,
        **(chosen["config"] if chosen else {}),
        "recipe": chosen["recipe"] if chosen else {**RECIPE[key]},
        "hidden_preserved": chosen is None or "hidden" not in chosen["config"],
        "seed_preserved": True,
        "decision_status": decision_status, "model_call_id": call_ids[0], "model_call_ids": call_ids,
        "forced_plan_rule": forced_reason,
        "corrective_reasks": reasks,
        "agent_select": choice, **provenance,
        "parent_artifact_id": parent_id,
        "train_sha256": data_summary["train_sha256"], "validation_sha256": data_summary["validation_sha256"],
        "knowledge_sources": knowledge_meta.get("sources", []),
        "knowledge_digest": knowledge_meta.get("digest", ""),
    }
    submitted = None
    candidate = Path(chosen["output"]) if chosen else None
    if candidate is not None:
        code_paths = _copy_sources(candidate, key)
        decision_record = {**provenance, "plan_call_id": plan_receipt.call_id,
                           "plan_reply_excerpt": plan_receipt.text[:2000], "plan": plan, "agent_select": choice,
                           "trials": trial_view, "select_call_id": select_receipt.call_id if select_receipt else None,
                           "parent_local_public_metric": parent_metric, "public_data": data_summary,
                           "knowledge": {**knowledge_meta, "notes": reference_notes},
                           "note": "只做输出格式与参数范围校验；取舍在训练之后由 agent 依据候选的公开指标作出"}
        (candidate / "decision.json").write_text(
            json.dumps(decision_record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        submitted = rnd.submit_candidate(candidate, hypothesis=hypothesis, change_summary=change_summary,
                                         configuration=configuration, seed=seed, checkpoint_paths=["checkpoint.npz"],
                                         code_paths=code_paths, predict_argv=PREDICT_ARGV)
    selected_id = submitted["artifact_id"] if submitted else (parent_id if choice == "parent" else choice)
    candidate_metric = None
    if submitted:
        candidate_metric = _official_metric(submitted.get("summary") or submitted.get("validation"), metric)
    platform_delta = None
    if candidate_metric is not None and platform_parent_metric is not None:
        platform_delta = (candidate_metric - platform_parent_metric) if direction == "higher" else (platform_parent_metric - candidate_metric)
    selection = {
        "status": status, "selection_mode": "agent", "agent_select": choice,
        "selected_artifact_id": selected_id, "parent_artifact_id": parent_id,
        "candidate_artifact_id": submitted["artifact_id"] if submitted else None,
        "metric": metric, "direction": direction,
        "parent_platform_metric": platform_parent_metric, "candidate_platform_metric": candidate_metric,
        "parent_local_metric": parent_metric,
        "trial_local_metrics": {str(item["index"]): item["metric"] for item in trials},
        "platform_delta": platform_delta,
        "consecutive_degenerate_rounds": degenerate_streak,
        "parent_metric_source": "start.current_validation", "candidate_metric_source": "candidate_response.summary.metrics",
        "note": "取舍发生在训练之后、提交之前，依据各试验在公开验证集上的本地指标；没有自动闸门或 min_delta",
    }
    ledger_row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "stage": LEDGER_STAGE,
                  "dataset_key": key, "round_index": rnd.round_index, "metric": metric,
                  "direction": direction, "action": plan["action"], "trials": trial_view,
                  "adopted": chosen["config"] if chosen else None, "agent_select": choice,
                  "selected_artifact_id": selected_id, "parent_artifact_id": parent_id,
                  "candidate_artifact_id": submitted["artifact_id"] if submitted else None,
                  "parent_metric": parent_metric, "candidate_metric": candidate_metric, "platform_delta": platform_delta,
                  # 数据指纹随账本行落盘：下一轮 _plan_request 按它比对出 data_seen_rounds
                  # （漏写会使指纹永远失配、判据恒报"新数据"）。哈希原文不进提示词，view 投影已剔除。
                  "train_sha256": data_summary["train_sha256"], "validation_sha256": data_summary["validation_sha256"],
                  "decision_status": decision_status, "forced_plan_rule": forced_reason, **provenance,
                  "model_call_id": call_ids[0], "model_call_ids": call_ids, "corrective_reasks": reasks,
                  "consecutive_degenerate_rounds": degenerate_streak}
    if degenerate is not None:
        ledger_row["model_reply_excerpt"] = degenerate[:500]
    with (state / LEDGER_NAME).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(ledger_row, ensure_ascii=False, allow_nan=False) + "\n")
    state_record = {"format": "contest-submission-state.v1", "dataset_key": key,
                    "round_index": rnd.round_index, "configuration": configuration, "selection": selection,
                    "candidate_summary": (submitted or {}).get("summary"), "public_data": data_summary}
    encoded = json.dumps(state_record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    (state / "latest.json").write_text(encoded, encoding="utf-8")
    with (state / "rounds.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(state_record, ensure_ascii=False, allow_nan=False) + "\n")
    rnd.save_state(state)
    reason = ("方案调用 %s：action=%s；取舍调用 %s：agent_select=%s，状态 %s。共试 %d 组，父模型 %s=%s，候选 %s=%s（%s）。"
              "取舍在训练后作出，没有自动闸门或 min_delta；指标只作记录。" % (
                  call_ids[0], plan["action"], call_ids[-1], choice, status, len(trials), metric,
                  _format_metric(parent_metric), metric, _format_metric(candidate_metric), direction))
    rnd.finish(selected_artifact_id=selected_id, hypothesis=hypothesis, change_summary=change_summary,
               reason=reason, configuration={**configuration, "selection": selection}, seed=seed,
               history_ids=[item["id"] for item in history], model_call_ids=list(rnd.call_ids))


_CACHED_PATH = None
_CACHED_MODEL = None


def _cached_model(model_dir):
    global _CACHED_PATH, _CACHED_MODEL
    checkpoint = Path(os.environ.get("CONTEST_ARTIFACT_PATH") or (Path(model_dir) / "checkpoint.npz"))
    cache_key = str(checkpoint)
    if _CACHED_MODEL is None or _CACHED_PATH != cache_key:
        _CACHED_MODEL = Model.load(checkpoint)
        _CACHED_PATH = cache_key
    return _CACHED_MODEL


def predict_batch(samples, model_dir):
    if not samples:
        return []
    model = _cached_model(model_dir)
    for sample in samples:
        if sample.task != model.meta["task"]:
            raise ValueError("prediction task differs from checkpoint task")
    return predict_batch_outputs(model, [sample.inputs for sample in samples])


def predict(sample, model_dir):
    return predict_batch([sample], model_dir)[0]
