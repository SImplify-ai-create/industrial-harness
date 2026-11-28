"""提示词分层与门禁规则（g2）：内核锁定、结论作用域、数字核验、反例留档、矛盾检查、检查点复验。

三层
1. 内核（不可改）：输出协议与字段、每线超参空间与值域、规则红线、十轮闭环与 parent 回退语义。
   内核文本用固定标记包裹，sha256 锁进每线 manifest 的 kernel 字段；任何版本正文出现内核标记、
   或内核被换掉，整版拒绝。内核不在版本文件里，版本 diff 天然碰不到它。
2. 线别硬约束：manifest 的 constraints（与 contest_submission.ALLOWED 对齐），默认不动；
   要改必须带二次确认记录（state/prompt_evolution/constraints-<line>.json），候选正文写出域外取值直接拒。
3. 其余可改：新增的结论句带作用域与依据（依据：文件#字段；适用：某线；范围：设置）。替换旧结论要写明旧结论
   为什么失效（supersedes + invalid_reason），不能无声覆盖。

门禁（版本化：RULES_VERSION + RULES 的 sha256，每次判定都记下，规则改动需二次确认）
- 晋升样本：≥3 条 dev 记录翻转且失败聚类 ≥2 条；只翻转 1 条的进候选池标为线索（lead），不改 active；
- 数字可核验：正文里的数值必须能在实测文件、基准或契约里找到（按小数位四舍五入比对），对不上直接拒；
- 反例留档：被新句覆盖掉的实测反例写入 counter_evidence，下一轮进化先读它，重复被证伪的断言直接拒；
- 禁止全称断言：新增句没有枚举覆盖证据时不许出现 都/一律/从不/全部/所有/任何；
- 矛盾检查：新句与同文件已有结论冲突时必须替换原句，冲突未解决不许晋升；
- 检查点复验：每次采纳登记一个可证伪条件，下一次该线进化时用现有基准与回放复验，不成立自动退回 parent；
- 删句登记：候选里消失的带结论旧句，必须在该版本 metrics 的 supersedes 里逐句列出并写 invalid_reason，
  否则判 unjustified_removal / missing_invalid_reason；
- 规则锁：规则 sha 与 gate_rules.json 不一致又没 --confirm-rules 时，进化在消费触发前中止；
- token 比例只算方案阶段（取舍阶段多一次调用，与提示词长短无关）。

反例留档有两个来源：提交基准 dev 切片的 gold（新句给字段排了推荐取值时，列出最优取值不在其内的父状态，
覆盖学习率、续训轮数、批大小、截顶）与 outputs/space_probe/class_weights.json（类别权重）。

用法
    python tools/prompt_gate.py kernel --line A            # 生成/校验内核与线别约束
    python tools/prompt_gate.py rules                      # 校验门禁规则版本与锁
    python tools/prompt_gate.py recheck --line A --version v4-g2 [--no-apply]
    python tools/prompt_gate.py audit --line B
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import prompt_registry as pr  # noqa: E402

GATE_FORMAT = "harness.prompt-gate.v2"
RULES_VERSION = "g2"
KERNEL_FORMAT = "harness.prompt-kernel.v1"
KERNEL_BEGIN = "<!-- KERNEL:BEGIN -->"
KERNEL_END = "<!-- KERNEL:END -->"
GATE_MARK = "<!-- KERNEL"
MIN_FLIPS = 3
MIN_CLUSTER_ROWS = 2
VERIFY_UTILITY_SLACK = 0.02

# 全称断言与"互有胜负"的判定词；"均衡"里的"均"不算，先剔除再匹配。
UNIVERSAL_WORDS = ("都", "一律", "从不", "全部", "所有", "任何")
MIXED_WORDS = ("互有胜负", "没有稳定规律", "不稳定", "无稳定收益", "时好时坏")
UNIFORM_WORSE = ("都低于", "都劣于", "都变差", "一致变差", "均低于", "均劣于")
UNIFORM_BETTER = ("都优于", "一致更好", "都更好", "均优于")
GENERIC_WORSE = ("低于", "变差", "劣于", "更差")
GENERIC_BETTER = ("优于", "更好")

TOPICS = {
    "class_weight_factor": ("class_weight_factor", "类别权重"),
    "target_cap": ("target_cap", "截顶"),
    "group_balanced": ("group_balanced", "分组均衡"),
    "learning_rate": ("learning_rate", "学习率"),
    "epochs": ("epochs", "续训轮数", "轮数", "续训"),
    "batch_size": ("batch_size", "批大小"),
    "selection": ("selection", "取档"),
    "skip": ("skip", "跳过"),
}
SCOPE_MARK = "依据："


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- 规则版本化

def rules():
    """门禁规则本身也版本化：内容固定在这里，sha256 写进每次判定；改动要二次确认。"""
    spec = {
        "version": RULES_VERSION,
        "min_flips": MIN_FLIPS, "min_cluster_rows": MIN_CLUSTER_ROWS,
        "verify_min_utility_drop": VERIFY_UTILITY_SLACK,
        "kernel_markers": [KERNEL_BEGIN, KERNEL_END],
        "universal_words": list(UNIVERSAL_WORDS), "mixed_words": list(MIXED_WORDS),
        "layers": ["kernel", "line_constraints", "editable"],
        "require_scope_for_numbers": True,
        "require_removal_reason": True,
        "abort_on_rules_drift": True,
        "token_basis": "plan",
        "counter_evidence_sources": ["benchmarks/submission/bench.jsonl#gold.trial", "outputs/space_probe/class_weights.json"],
        "topic_words": {name: list(words) for name, words in TOPICS.items()},
        "kernel_locked": True,
    }
    raw = json.dumps(spec, ensure_ascii=False, sort_keys=True)
    return dict(spec, sha256="sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16])


def lock_rules(root, confirm=False):
    """规则锁：首次落盘，之后 sha 变化必须 --confirm-rules 才允许重锁并留二次确认记录。"""
    path = Path(root) / "state" / "prompt_evolution" / "gate_rules.json"
    spec = rules()
    if path.exists():
        held = json.loads(path.read_text(encoding="utf-8"))
        if held.get("sha256") == spec["sha256"]:
            return {"ok": True, "rules": spec, "changed": False}
        if not confirm:
            return {"ok": False, "rules": spec, "held": held,
                    "problem": "门禁规则已变化（%s → %s）：确认后用 --confirm-rules 重锁"
                               % (held.get("version"), spec["version"])}
        history = list(held.get("history") or []) + [{"at": now(), "version": held.get("version"),
                                                      "sha256": held.get("sha256"),
                                                      "confirmed_by": "operator"}]
    else:
        history = []
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"rules": spec, "version": spec["version"], "sha256": spec["sha256"],
                                "locked_at": now(), "history": history}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return {"ok": True, "rules": spec, "changed": path.exists()}


# ----------------------------------------------------------------- 内核

def _fmt(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def build_kernel(cs):
    """内核文本：四类不可改内容，全部由契约现算，避免手写漂移。"""
    rows = []
    for key in ("A", "B", "C"):
        parts = []
        for name, seq in cs.ALLOWED[key].items():
            parts.append("%s∈{%s}" % (name, ",".join(_fmt(item) for item in seq)))
        rows.append("- %s：%s；selection∈{%s}。" % (key, "；".join(parts), ",".join(cs.SELECTION)))
    budget = []
    for key in ("A", "B", "C"):
        budget.append("%s ≤%d 条/≤%d epoch 当量" % (key, cs.BUDGET[key]["max_trials"], cs.BUDGET[key]["max_epoch_cost"]))
    lines = [
        KERNEL_BEGIN,
        "【内核·不可改｜由 contest_submission 契约固定，任何改动整版拒绝】",
        "1. 输出协议与字段",
        '- 方案阶段只回复 {"action":"train","trials":[...]} 或 {"action":"skip","select":<选项>}。',
        "- 每条试验的字段恰好是 defaults 列出的键（可选 hidden），取值必须落在 trial_fields 内。",
        '- 取舍阶段只回复 {"select":<选项>}，选项来自 parent、trial:<n>、earlier_artifacts。',
        "- 不要输出解释、单位或 Markdown 代码块。",
        "2. 每线超参空间与值域",
        *rows,
        "- 轮内预算：%s。" % "；".join(budget),
        "3. 规则红线",
        "- 隐藏集只在第 10 轮评估一次；此前各轮不得使用隐藏集或隐藏指标。",
        "- 每轮只产出一个产物；不得为了有产出而采用更差的候选。",
        "- 不得编造平台未提供的指标；引用数字必须来自公开数据或本地实测文件。",
        "- 不得修改随机种子。",
        "4. 十轮闭环与 parent 回退",
        "- 每轮训练前定试验方案，从父检查点续训；训练后按公开验证指标定取舍。",
        "- 候选不优于父产物与既有产物时选 parent，或选回 earlier_artifacts 里公开指标更好的旧产物。",
        "- 连续多轮没有收益时可以 skip，并指定保留哪个已有产物。",
        KERNEL_END,
    ]
    return "\n".join(lines)


def ensure_kernel(registry_dir, cs, confirm=False):
    """把内核与线别约束锁进 manifest；已有则校验 sha。内核被换掉（非 confirm）直接失败。"""
    registry_dir = Path(registry_dir)
    manifest = pr.load_manifest(registry_dir)
    text = build_kernel(cs)
    digest = sha(text)
    held = manifest.get("kernel") or {}
    if held and held.get("sha256") != digest:
        if not confirm:
            raise SystemExit("内核与契约不一致（manifest %s，现算 %s）：确认后用 --confirm-kernel 重锁"
                             % (held.get("sha256"), digest))
        history = list(held.get("history") or []) + [{"at": now(), "sha256": held.get("sha256"),
                                                      "confirmed_by": "operator"}]
    else:
        history = list(held.get("history") or [])
    manifest["kernel"] = {"format": KERNEL_FORMAT, "sha256": digest, "text": text,
                          "created_at": held.get("created_at") or now(),
                          "locked_at": now(), "history": history,
                          "source": "由 contest_submission 的 ALLOWED/DEFAULTS/BUDGET/SELECTION 与协议红线生成"}
    constraints = {}
    for name, seq in cs.ALLOWED[manifest["line"]].items():
        constraints[name] = list(seq)
    constraints["selection"] = list(cs.SELECTION)
    held_constraints = manifest.get("constraints") or {}
    if held_constraints and held_constraints.get("values") != constraints and not confirm:
        raise SystemExit("线别硬约束与契约不一致（%s）：确认后用 --confirm-constraints 重锁"
                         % manifest["line"])
    if held_constraints.get("values") != constraints:
        confirmations = list(held_constraints.get("confirmations") or []) + (
            [{"at": now(), "from": held_constraints.get("values"), "to": constraints,
              "confirmed_by": "operator"}] if held_constraints else [])
        manifest["constraints"] = {"layer": 2, "values": constraints,
                                   "confirmations": confirmations, "confirmed_at": now()}
    pr._save(manifest, registry_dir)
    return {"ok": True, "kernel_sha256": digest, "constraints": constraints}


def compose(text, manifest):
    """运行与回放共用：内核在前，版本正文在后；内核缺失或被改都直接失败。"""
    kernel = (manifest or {}).get("kernel") or {}
    body = kernel.get("text") or ""
    if not body:
        raise ValueError("prompt registry has no kernel block")
    if sha(body) != kernel.get("sha256"):
        raise ValueError("prompt kernel drifted from registry")
    return body.rstrip("\n") + "\n\n" + text


# ----------------------------------------------------------------- 数字核验

_NUM = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w])")
_EVIDENCE = {}


def _plain(value):
    if value is None:
        return "None"
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _variants(value):
    out = set()
    for precision in range(0, 7):
        try:
            out.add(_plain(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-precision),
                                                               rounding=ROUND_HALF_UP)))
        except (InvalidOperation, ValueError):
            continue
    return out


def _walk(node, out):
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        out.append(float(node))
    elif isinstance(node, dict):
        for value in node.values():
            _walk(value, out)
    elif isinstance(node, list):
        for value in node:
            _walk(value, out)


def _read_jsonl(path):
    if not Path(path).exists():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def evidence_numbers(root, line, cs):
    """可核验的来源：公开验证实测、提交基准、实验账本、契约值域、本线注册表里已登记的分数。"""
    key = (str(root), line)
    if key in _EVIDENCE:
        return _EVIDENCE[key]
    root = Path(root)
    values = []
    for path in sorted((root / "outputs" / "space_probe").glob("*.json")):
        try:
            _walk(json.loads(path.read_text(encoding="utf-8")), values)
        except (json.JSONDecodeError, OSError):
            continue
    for row in _read_jsonl(root / "benchmarks" / "submission" / "bench.jsonl"):
        if line and row.get("dataset_key") != line:
            continue
        _walk([row.get("parent_metric"), row.get("gold"), row.get("earlier")], values)
        for curve in (row.get("curves") or {}).values():
            _walk(curve, values)
    for row in _read_jsonl(root / "state" / "experiments.jsonl"):
        if line and row.get("dataset_key") not in (None, line):
            continue
        _walk([row.get("parent_metric"), row.get("candidate_metric"), row.get("platform_delta")], values)
    for name, seq in cs.ALLOWED[line].items():
        _walk(list(seq), values)
    _walk(cs.DEFAULTS[line], values)
    _walk([list(item) for item in cs.CLASS_WEIGHT_FACTOR], values)
    registry = root / "prompts" / "submission" / line / "manifest.json"
    if registry.exists():
        for entry in (json.loads(registry.read_text(encoding="utf-8")).get("versions") or {}).values():
            _walk(entry.get("metrics"), values)
    allowed = set()
    for value in values:
        allowed |= _variants(value)
    _EVIDENCE[key] = allowed
    return allowed


def _snippet(text, start, end):
    left = max(text.rfind("。", 0, start), text.rfind("\n", 0, start), text.rfind("；", 0, start))
    right = min([pos for pos in (text.find("。", end), text.find("\n", end), text.find("；", end))
                 if pos != -1] or [len(text)])
    return text[left + 1:right][:160]


def unverifiable_numbers(text, allowed):
    bad = []
    for match in _NUM.finditer(text):
        token = match.group(1)
        before = text[max(0, match.start() - 2):match.start()]
        if before.endswith("v") or before.endswith("L"):
            continue
        try:
            value = Decimal(token)
        except InvalidOperation:
            continue
        if "." not in token and abs(value) < 50:      # 轮数/条数/倍数/类号等结构性整数
            continue
        if _plain(value) not in allowed:
            bad.append({"number": token, "sentence": _snippet(text, match.start(), match.end())})
    return bad


# ----------------------------------------------------------------- 结论句

def _sentences(text):
    parts = re.split(r"[。\n；]", text)
    return [part.strip() for part in parts if part.strip()]


def _sentences_with_paragraph(text):
    """按段落切句：同一段里后面没点名字段的句子继承前一句的字段（"单类调整也都低于不调"说的仍是类别权重）。"""
    out = []
    for index, paragraph in enumerate(re.split(r"\n+", text)):
        for sentence in re.split(r"[。；]", paragraph):
            sentence = sentence.strip()
            if sentence:
                out.append((index, paragraph, sentence))
    return out


def _annotated(text):
    """每句配上字段与所在段落（作用域标记按段落识别，避免被句号切断）。"""
    out, carried = [], {}
    for paragraph_index, paragraph, sentence in _sentences_with_paragraph(text):
        topics = _topics(sentence) or carried.get(paragraph_index, [])
        if topics:
            carried[paragraph_index] = topics
        out.append({"sentence": sentence, "topics": topics, "paragraph": paragraph})
    return out


def new_sentences(parent_text, candidate_text):
    old = set(_sentences(parent_text))
    return [sentence for sentence in _sentences(candidate_text) if sentence not in old]


def _clean(sentence):
    return sentence.replace("均衡", "平衡").replace("不均衡", "不平衡")


def _universal(sentence):
    clean = _clean(sentence)
    return [word for word in UNIVERSAL_WORDS if word in clean]


def _polarity(sentence):
    if any(word in sentence for word in MIXED_WORDS):
        return "mixed"
    if any(word in sentence for word in UNIFORM_WORSE):
        return "uniform_worse"
    if any(word in sentence for word in UNIFORM_BETTER):
        return "uniform_better"
    if any(word in sentence for word in GENERIC_WORSE):
        return "worse"
    if any(word in sentence for word in GENERIC_BETTER):
        return "better"
    return None


def _topics(sentence):
    return [name for name, words in TOPICS.items() if any(word in sentence for word in words)]


def _conflict(left, right):
    """同一字段上的两种方向：单向断言 vs 互有胜负，或一优一劣。"""
    a, b = _polarity(left), _polarity(right)
    if a is None or b is None:
        return False
    if a == "mixed" and b.startswith("uniform"):
        return True
    if b == "mixed" and a.startswith("uniform"):
        return True
    return {a, b} in ({"better", "worse"}, {"uniform_better", "uniform_worse"})


def has_scope(sentence):
    return SCOPE_MARK in sentence and "适用" in sentence


def _is_claim(sentence):
    """带结论的句子：点了某字段的趋势，或含有数字。删掉这样的句子必须登记原因。"""
    return bool(_topics(sentence)) or _polarity(sentence) is not None or bool(_NUM.search(sentence))


def unjustified_removals(removed, metrics):
    """父版本里被删掉的结论句，必须在 metrics.supersedes 里逐句列出，并写明 invalid_reason。"""
    metrics = metrics or {}
    supersedes = [item.strip() for item in (metrics.get("supersedes") or []) if isinstance(item, str) and item.strip()]
    violations = []
    for sentence in removed:
        # 登记项必须就是这一句（允许带标点的前后缀），拿整段旧文来充数不算
        if not any(item.startswith(sentence) or sentence.startswith(item) for item in supersedes):
            violations.append({"rule": "unjustified_removal",
                               "detail": "删掉了带结论的旧句，但 metrics.supersedes 里没有列出这一句",
                               "sentence": sentence[:160]})
    if removed and not (isinstance(metrics.get("invalid_reason"), str) and metrics["invalid_reason"].strip()):
        violations.append({"rule": "missing_invalid_reason",
                           "detail": "替换旧结论必须写明旧结论为什么失效（metrics.invalid_reason）"})
    return violations


def check_candidate(parent_text, candidate_text, manifest, root=None, line=None, cs=None, refuted=(),
                    metrics=None):
    """新版本相对父版本的静态门禁：内核、数字、全称断言、作用域、矛盾、重复反例、删句登记。

    metrics 是候选版本登记时要写进注册表的指标；删了旧句的候选从这里读 supersedes 与 invalid_reason。
    """
    if cs is None:
        import contest_submission as cs  # 延迟导入，避免循环
    line = line or manifest.get("line")
    violations = []
    if GATE_MARK in candidate_text:
        violations.append({"rule": "kernel_touched", "detail": "版本正文不得包含内核标记或改写内核"})
    old = set(_sentences(parent_text))
    kept = set(_sentences(candidate_text))
    added = [item for item in _annotated(candidate_text) if item["sentence"] not in old]
    existing = [item for item in _annotated(parent_text) if item["sentence"] in kept]   # 只跟留下的旧结论比
    allowed = evidence_numbers(root or ROOT, line, cs)
    removed = [sentence for sentence in _sentences(parent_text) if sentence not in kept and _is_claim(sentence)]
    violations += unjustified_removals(removed, metrics)
    for item in added:
        sentence, topics = item["sentence"], item["topics"]
        bad = unverifiable_numbers(sentence, allowed)
        for hit in bad:
            violations.append({"rule": "unverifiable_number", "detail": "%s 找不到可核验来源" % hit["number"],
                               "sentence": hit["sentence"]})
        words = _universal(sentence)
        scoped = has_scope(sentence) or has_scope(item["paragraph"])
        if words and not scoped:
            violations.append({"rule": "universal_claim",
                               "detail": "全称断言 %s 没有枚举覆盖证据，改写为条件式" % "/".join(words),
                               "sentence": sentence})
        if _NUM.search(sentence) and not scoped:
            violations.append({"rule": "missing_scope",
                               "detail": "含数字的结论必须写明作用域与依据（依据：文件#字段；适用：某线；范围：设置）",
                               "sentence": sentence})
        for topic in topics:
            for other in existing:
                if topic in other["topics"] and _conflict(sentence, other["sentence"]):
                    violations.append({"rule": "contradiction", "topic": topic,
                                       "detail": "与同文件已有结论冲突，必须替换原句而不是追加",
                                       "sentence": sentence, "existing": other["sentence"][:160]})
            for ref in refuted:
                if ref.get("topic") == topic and _polarity(sentence) == ref.get("polarity"):
                    violations.append({"rule": "repeats_refuted_claim", "topic": topic,
                                       "detail": "复述了上一轮已被反例否证的断言",
                                       "sentence": sentence})
    values = (manifest.get("constraints") or {}).get("values") or {}
    for item in added:
        for name, seq in values.items():
            if name in item["sentence"]:
                for hit in unverifiable_numbers(item["sentence"], {_plain(Decimal(repr(float(v))))
                                                                   for v in seq if isinstance(v, (int, float))}):
                    violations.append({"rule": "constraint_violation",
                                       "detail": "%s 的取值 %s 不在本线硬约束 %s 内"
                                                 % (name, hit["number"], sorted(seq)),
                                       "sentence": item["sentence"]})
    gold = gold_evidence(added, line, cs, root or ROOT)
    counter = [item for item in gold if item["counter"]] + counter_evidence(
        {topic for item in added for topic in item["topics"]},
        {_polarity(item["sentence"]) for item in added}, root or ROOT)
    return {"ok": not violations, "violations": violations, "added": [item["sentence"] for item in added],
            "removed": removed, "gold_support": gold, "counter_evidence": counter, "rules": rules()}


def counter_evidence(topics, polarities, root):
    """被新句覆盖掉的实测反例：从公开验证实测里找与断言方向相反的配置。"""
    path = Path(root) / "outputs" / "space_probe" / "class_weights.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if "class_weight_factor" not in set(topics) or "uniform_worse" not in set(polarities):
        return []
    items = []
    for setting, block in (data.get("results") or {}).items():
        base = (block.get("balanced") or {}).get("macro_f1") if isinstance(block.get("balanced"), dict) else None
        if not isinstance(base, (int, float)):
            continue
        for name, value in block.items():
            score = value.get("macro_f1") if isinstance(value, dict) else None
            if name == "balanced" or not isinstance(score, (int, float)) or score <= base:
                continue
            items.append({"topic": "class_weight_factor", "polarity": "better", "delta": round(score - base, 4),
                          "source": "outputs/space_probe/class_weights.json#results.%s.%s.macro_f1" % (setting, name),
                          "detail": "%s 下 %s=%.4f 高于均衡 %.4f（+%.4f）"
                                    % (setting, name, score, base, score - base)})
    items.sort(key=lambda item: -item["delta"])
    return [{key: item[key] for key in ("topic", "polarity", "source", "detail")} for item in items[:5]]


# ----------------------------------------------------------------- 基准反例

_RANGE = re.compile(r"(\d+(?:\.\d+)?)\s*[–\-~～至]\s*(\d+(?:\.\d+)?)")
FIELD_LABELS = {"learning_rate": "学习率", "epochs": "续训轮数", "batch_size": "批大小", "target_cap": "截顶"}
BENCH_SOURCE = "benchmarks/submission/bench.jsonl#gold.trial"


def _decimal(token):
    try:
        return Decimal(repr(token) if not isinstance(token, str) else token)
    except (InvalidOperation, TypeError, ValueError):
        return None


def recommended_values(sentence, seq):
    """新句给某字段排出的推荐取值：单值按白名单对号，区间（如 4–8 轮）把区间内的白名单取值都算上。"""
    seq = {_decimal(value) for value in seq}
    covered = {value for token in _NUM.findall(sentence) if (value := _decimal(token)) in seq}
    for lo, hi in _RANGE.findall(sentence):
        low, high = _decimal(lo), _decimal(hi)
        if low is not None and high is not None:
            covered |= {value for value in seq if low <= value <= high}
    return covered


def gold_evidence(added, line, cs, root):
    """逐个字段核对新句的推荐取值与本线 dev 父状态的 gold：states 是有最优试验的父状态数，
    counter 是其中最优取值落在推荐之外的那些（留档，供下一轮进化先读）。test 切片封存，不参与。"""
    if not line or cs is None:
        return []
    rows = [row for row in _read_jsonl(Path(root) / "benchmarks" / "submission" / "bench.jsonl")
            if row.get("dataset_key") == line and row.get("split", "dev") == "dev"
            and isinstance((row.get("gold") or {}).get("trial"), dict)]
    if not rows:
        return []
    out, seen = [], set()
    for item in added:
        for field in item["topics"]:
            if field not in FIELD_LABELS or field not in (getattr(cs, "ALLOWED", {}).get(line) or {}):
                continue
            covered = recommended_values(item["sentence"], cs.ALLOWED[line][field])
            if not covered or (field, frozenset(covered)) in seen:
                continue
            seen.add((field, frozenset(covered)))
            hits = [row for row in rows if _decimal(row["gold"]["trial"].get(field)) in covered]
            misses = [row for row in rows if row not in hits]
            out.append({
                "topic": field, "polarity": "prefers", "values": [_plain(value) for value in sorted(covered)],
                "states": len(rows), "matching": len(hits), "counter": len(misses),
                "counter_rows": [{"id": row.get("id"), "gold": row["gold"]["trial"].get(field)} for row in misses[:5]],
                "source": "%s.%s（split=dev）" % (BENCH_SOURCE, field),
                "detail": "%s 推荐取值 %s：%d 个 dev 父状态里 %d 个的最优取值不在其内%s" % (
                    FIELD_LABELS[field], "/".join(_plain(value) for value in sorted(covered)), len(rows), len(misses),
                    "" if not misses else "（" + "，".join(
                        "%s=%s" % (row["id"], _plain(_decimal(row["gold"]["trial"].get(field)))) for row in misses[:5])
                    + "）")})
    return out


# ----------------------------------------------------------------- 检查点复验

def verification_record(metrics, slice_ids):
    """每次采纳登记一个可证伪条件：下一次同线进化用现有基准与回放复验。"""
    return {
        "condition": "best_rate >= 采纳时基线，且 utility_mean >= 采纳时基线 - %.2f" % VERIFY_UTILITY_SLACK,
        "parent": metrics.get("parent"),
        "baseline": {"best_rate": (metrics.get("dev_slice") or {}).get("best_rate"),
                     "utility_mean": (metrics.get("dev_slice") or {}).get("utility_mean"),
                     "records": (metrics.get("dev_slice") or {}).get("records"),
                     "slice_ids": list(slice_ids)},
        "checkpoint": "next_evolution_run_on_this_line",
        "status": "pending", "registered_at": now(),
    }


def evaluate_verification(verification, score):
    baseline = verification.get("baseline") or {}
    best = score.get("best_rate")
    utility = score.get("utility_mean")
    ok = (best is not None and baseline.get("best_rate") is not None
          and best >= baseline["best_rate"] - 1e-9
          and (utility or 0) >= (baseline.get("utility_mean") or 0) - VERIFY_UTILITY_SLACK)
    return {"ok": ok, "best_rate": best, "utility_mean": utility,
            "baseline": {key: baseline.get(key) for key in ("best_rate", "utility_mean")}}


def _flips(metrics):
    gain = metrics.get("gain_best_rate")
    records = (metrics.get("dev_slice") or {}).get("records")
    if gain is None or not records:
        return None
    return int(round(gain * records))


def recheck_version(registry_dir, version, root=None, cs=None):
    """按新门禁重审一个已登记版本：样本、静态规则、记录在案的实测。返回结论，不改任何状态。"""
    registry_dir = Path(registry_dir)
    manifest = pr.load_manifest(registry_dir)
    entry = (manifest.get("versions") or {}).get(version)
    if entry is None:
        raise SystemExit("版本未登记：%s" % version)
    metrics = entry.get("metrics") or {}
    parent_version = entry.get("parent")
    if not parent_version:
        raise SystemExit("%s 没有父版本，无法按门禁重审" % version)
    parent_text = pr.load(parent_version, registry_dir)["text"]
    text = pr.load(version, registry_dir)["text"]
    static = check_candidate(parent_text, text, manifest, root=root or ROOT,
                             line=manifest.get("line"), cs=cs, metrics=metrics)
    flips = _flips(metrics)
    support = (metrics.get("cluster") or {}).get("count")
    reasons = []
    if flips is not None and flips < MIN_FLIPS:
        reasons.append({"rule": "min_flips", "detail": "%d 条 dev 记录翻转 < %d 条（只够候选池线索）"
                                                     % (flips, MIN_FLIPS)})
    if support is not None and support < MIN_CLUSTER_ROWS:
        reasons.append({"rule": "min_cluster_rows", "detail": "失败聚类只有 %d 条 < %d 条"
                                                           % (support, MIN_CLUSTER_ROWS)})
    reasons += static["violations"]
    return {"version": version, "parent": parent_version, "passed": not reasons,
            "flips": flips, "support": support, "reasons": reasons,
            "counter_evidence": static["counter_evidence"], "rules": static["rules"]}


def apply_recheck(registry_dir, conclusion, ledger=None):
    """复验不成立：退回 parent，并把失效原因与反例写进该版本记录。"""
    registry_dir = Path(registry_dir)
    if conclusion["passed"]:
        return {"rolled_back": False}
    pr.record_metrics(conclusion["version"], {
        "recheck": {"at": now(), "gate": GATE_FORMAT, "passed": False,
                    "reasons": conclusion["reasons"], "rolled_back_to": conclusion["parent"],
                    "rules": conclusion["rules"]},
        "counter_evidence": conclusion["counter_evidence"],
    }, root=registry_dir)
    pr.activate(conclusion["parent"], root=registry_dir, credential=pr.make_credential(
        conclusion["parent"], "rollback", "recheck",
        "按新门禁复验不通过，退回 parent",
        reason="; ".join(str(item.get("rule")) for item in conclusion["reasons"]),
        verification=pr.rollback_verification(conclusion["parent"], root=registry_dir)))
    if ledger is not None:
        from evolve_prompts import append_jsonl, release_claims
        release_claims(conclusion["version"], root=registry_dir)
        append_jsonl(ledger, {"ts": now(), "action": "submission_prompt_recheck_rollback",
                              "line": pr.load_manifest(registry_dir).get("line"),
                              "from": conclusion["version"], "to": conclusion["parent"],
                              "flips": conclusion["flips"], "support": conclusion["support"],
                              "reasons": [item.get("rule") for item in conclusion["reasons"]]})
    return {"rolled_back": True, "to": conclusion["parent"]}


def audit_line(registry_dir, root=None):
    """逐条核对本线所有进化候选（metrics 里有 cluster 的版本）；不改 active。"""
    manifest = pr.load_manifest(Path(registry_dir))
    results = []
    for name, entry in sorted((manifest.get("versions") or {}).items()):
        if name == "v1" or not (entry.get("metrics") or {}).get("cluster"):
            continue
        results.append(recheck_version(registry_dir, name, root=root))
    return {"line": manifest.get("line"), "active": manifest.get("active"),
            "gate": GATE_FORMAT, "rules": rules(), "versions": results}


# ----------------------------------------------------------------- CLI

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("kernel", "rules", "recheck", "audit"))
    parser.add_argument("--line", choices=("A", "B", "C"), default=None)
    parser.add_argument("--version", default=None)
    parser.add_argument("--root", default=None)
    parser.add_argument("--no-apply", action="store_true", help="recheck 只判定，不回退")
    parser.add_argument("--confirm-kernel", action="store_true")
    parser.add_argument("--confirm-constraints", action="store_true")
    parser.add_argument("--confirm-rules", action="store_true")
    args = parser.parse_args(argv)
    root = Path(args.root) if args.root else ROOT
    import contest_submission as cs  # noqa: E402
    import evolve_submission as es  # noqa: E402

    if args.command == "rules":
        result = lock_rules(root, confirm=args.confirm_rules)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result["ok"] else 1
    if args.command == "kernel":
        out = {"ok": True}
        for line in ([args.line] if args.line else ["A", "B", "C"]):
            out[line] = ensure_kernel(root / "prompts" / "submission" / line, cs,
                                       confirm=args.confirm_kernel or args.confirm_constraints)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    if args.command == "recheck":
        if not args.line or not args.version:
            raise SystemExit("recheck 需要 --line 与 --version")
        registry = root / "prompts" / "submission" / args.line
        conclusion = recheck_version(registry, args.version, root=root)
        applied = {"rolled_back": False}
        if not conclusion["passed"] and not args.no_apply:
            applied = apply_recheck(registry, conclusion, ledger=root / "state" / "knowledge_ledger.jsonl")
        report = {"at": now(), "gate": GATE_FORMAT, "line": args.line, **conclusion,
                  "applied": applied}
        target = root / "state" / "prompt_evolution" / ("gate_recheck-%s-%s.json" % (args.line, args.version))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"passed": conclusion["passed"], "flips": conclusion["flips"],
                          "support": conclusion["support"],
                          "reasons": [item["rule"] for item in conclusion["reasons"]],
                          "active": pr.load_manifest(registry)["active"], "applied": applied,
                          "report": str(target)}, ensure_ascii=False))
        return 0 if conclusion["passed"] else 1
    if args.command == "audit":
        lines = [args.line] if args.line else ["A", "B", "C"]
        out = {}
        for line in lines:
            out[line] = audit_line(root / "prompts" / "submission" / line, root=root)
            target = root / "state" / "prompt_evolution" / ("gate_audit-%s.json" % line)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(out[line], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({line: {"active": item["active"],
                                 "versions": {row["version"]: ("pass" if row["passed"] else "fail")
                                              for row in item["versions"]}}
                          for line, item in out.items()}, ensure_ascii=False))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
