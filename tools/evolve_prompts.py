"""提示词 / 规则 / 策略的可验证自进化：触发 → 失败聚类 → 账本分级编辑 → dev 回放 → 采纳或回滚 → 质检。

数据来源（全部本地、可复算）
- 冻结决策基准 benchmarks/decision/bench.jsonl（dev 用于决策，test 全程封存）；
- 本地检索库 knowledge_base：按失败类型 BM25 取证，只引用已登记 claim 的来源；
- 账本：state/knowledge_ledger.jsonl（历史编辑及其成败）、state/experiments.jsonl（闸门/回滚结论）、
  state/budget.jsonl（剩余 token）。

闭环
0. 触发：检索库内容、经验卡、实验账本结论、基准 sha、active 版本任一变化才重跑（指纹落盘），
   否则直接跳过不花 token；进化自己写的账本行不计入指纹，避免自我触发；
1. 用注册表里的 active 提示词在 dev 评估切片上跑一遍决策（LLM，缓存去重）；
2. 把错判按（gold, 预测, 崩塌类数, hidden 档, 误判集中度）聚类，按"损失收益"排序；
3. 按账本分级做**一处**编辑：同类失败每被拒一次升一级——
   L0 末段追加判断要点 → L1 前置硬性决策程序 → L2 注入实验账本统计（切片外 dev 的反事实）；
   三级用尽即记"提示词轨到顶"，这是转决策模型 SFT 的信号；
4. 候选在同一 dev 切片重放；accuracy +≥5pt（或期望收益 +≥0.005）、schema 错误不增、
   tokens/决策 ≤1.2× 才登记并激活，否则登记为 rejected，active 不变；
5. 规则轨：失败派生规则 + 账本阈值搜索，在全量 dev 上比反事实收益，胜出才标 candidate；
   规则永不自动上线；
6. 末端专业性质检：本轮若有采纳而引证不成立，active 回滚到本轮起点；
7. 全部结论写 knowledge_ledger，提示词版本写 prompt registry（禁止原地改）。

用法
    python tools/evolve_prompts.py                       # 有变化才跑
    python tools/evolve_prompts.py --force               # 忽略触发指纹
    python tools/evolve_prompts.py --offline              # 只跑规则轨，不调 LLM
    python tools/evolve_prompts.py --channel submission   # 官方提交提示词通道（prompts/submission），见 evolve_submission.py
"""
import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import prompt_registry  # noqa: E402
import verify_prompt_sources  # noqa: E402
from knowledge_base.retriever import KnowledgeBase  # noqa: E402

ACTIONS = ("continue", "reweight", "widen_and_reweight")
CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
MIN_ACCURACY_GAIN = 0.05     # 门禁：dev accuracy 至少 +5pt 或期望收益 +0.005
MIN_UTILITY_GAIN = 0.005
MAX_TOKEN_RATIO = 1.2
MAX_CHARS_GROWTH = 0.30
# 编辑梯子：同类失败每被拒一次升一档；只改一处，长度增幅 ≤30%
#   L0 末段追加判断要点 → L1 前置硬性决策程序 → L2 注入从账本挖出的条件规则
LADDER = ((0, "append_rule"), (1, "front_load_procedure"), (2, "inject_decision_table"))
TOKENS_PER_DECISION = 1200   # 预算护栏的估算口径（v1 实测约 950，留 1.2× 余量）
RULE_KEY = ("reweight", "widen_and_reweight")   # 规则轨对应的失败类型：先调权重再加宽


def use_root(root):
    """把全部读写路径切到指定根目录（缺省为本仓库根；多工作区与测试用）。"""
    global ROOT, PR_DIR, KB_DIR, BENCH, SLICE, CACHE, REPORTS, TRIGGER, LEDGER, BUDGET
    global EXPERIMENTS, RULES
    ROOT = Path(root)
    PR_DIR = ROOT / "prompts" / "decision"
    KB_DIR = ROOT / "knowledge_base"
    BENCH = ROOT / "benchmarks" / "decision" / "bench.jsonl"
    SLICE = ROOT / "benchmarks" / "decision" / "eval_slice.json"
    CACHE = ROOT / "artifacts" / "prompt_evolution" / "cache.jsonl"
    REPORTS = ROOT / "state" / "prompt_evolution"
    TRIGGER = REPORTS / "trigger.json"
    LEDGER = ROOT / "state" / "knowledge_ledger.jsonl"
    BUDGET = ROOT / "state" / "budget.jsonl"
    EXPERIMENTS = ROOT / "state" / "experiments.jsonl"
    RULES = PR_DIR / "rules.json"


use_root(ROOT)


# ----------------------------------------------------------------- 基础 I/O

def sha(text):
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path, row):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ----------------------------------------------------------------- 基准与切片

def load_bench():
    rows = read_jsonl(BENCH)
    if not rows:
        raise SystemExit("bench.jsonl 为空：先跑 tools/counterfactual_bench.py 与 tools/build_decision_bench.py")
    for row in rows:
        row["_group"] = row.get("observation_group")
    return rows


def freeze_slice(dev_rows, size):
    """确定性评估切片：gold 明确的记录优先，再按 id 哈希补足；写入 eval_slice.json 复现。"""
    if SLICE.exists():
        frozen = json.loads(SLICE.read_text(encoding="utf-8"))
        ids = set(frozen["ids"])
        picked = [row for row in dev_rows if row["id"] in ids]
        if picked:
            return picked, frozen
    ranked = sorted(dev_rows, key=lambda row: (row["gold_action"] is None, hashlib.sha256(row["id"].encode()).hexdigest()))
    picked = ranked[:size]
    frozen = {"created_at": now(), "size": len(picked), "ids": [row["id"] for row in picked],
              "gold_defined": sum(1 for row in picked if row["gold_action"]),
              "bench_sha256": sha(BENCH.read_text(encoding="utf-8"))}
    SLICE.parent.mkdir(parents=True, exist_ok=True)
    SLICE.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return picked, frozen


def delta_table(rows):
    """(观测组, 动作) → 实测 Δmacro_f1；以及每组的 best_delta / best_action。"""
    table, best = {}, {}
    for row in rows:
        key = (row["_group"], row["actual_action"])
        table[key] = row["delta"]
        if row["_group"] not in best or row["delta"] > best[row["_group"]]["delta"]:
            best[row["_group"]] = {"delta": row["delta"], "action": row["actual_action"]}
    return table, best


# ----------------------------------------------------------------- 触发

def fingerprints():
    """触发指纹。只取"内容"：检索库摘要、经验卡、闸门/回滚结论、基准 sha、active 版本；
    进化自己写的账本行（rule_evolve / prompt_evolve / …）不计入，否则每跑一次都会自我触发。"""
    def digest(value):
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]

    knowledge = sorted(
        (str(row.get("action")), str(row.get("source")), str(row.get("sha256")), str(row.get("card")))
        for row in read_jsonl(LEDGER) if row.get("action") in ("crawl", "extract"))
    outcomes = [row for row in read_jsonl(EXPERIMENTS) if row.get("stage") in ("gate", "rollback")]
    return {
        "bench_sha256": sha(BENCH.read_text(encoding="utf-8")),
        "knowledge_digest": KnowledgeBase.load(KB_DIR).digest(),
        "knowledge_ledger": digest(knowledge),
        "experiment_ledger": digest(outcomes),
        "active": prompt_registry.load_manifest(PR_DIR).get("active"),
    }


def trigger_due(current, force=False, path=None):
    """返回 (是否需要进化, 发生变化的指纹项)。path 缺省为 decision 通道的触发文件。"""
    trigger = Path(path or TRIGGER)
    if force:
        return True, ["--force"]
    if not trigger.exists():
        return True, ["first_run"]
    try:
        last = json.loads(trigger.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return True, ["trigger_unreadable"]
    changed = [key for key in current if (last.get("fingerprints") or {}).get(key) != current[key]]
    if changed:
        return True, changed
    # 内容没变但上轮留了没试过的编辑档位：继续进化，直到采纳或到顶
    pending = last.get("status") == "pending"
    return pending, ["pending"] if pending else []


def save_trigger(current, status, active, path=None):
    """只有提示词轨真正评估过才消费触发（ran）；离线/被拦截时保留，等下次有模型再跑。"""
    trigger = Path(path or TRIGGER)
    trigger.parent.mkdir(parents=True, exist_ok=True)
    trigger.write_text(json.dumps({"updated_at": now(), "status": status, "active": active,
                                   "fingerprints": current}, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")


# ----------------------------------------------------------------- 账本驱动的策略

def load_history():
    """知识账本里已试过的编辑：{(gold, predicted): [账本行…]}，时间序。"""
    history = defaultdict(list)
    for row in read_jsonl(LEDGER):
        if row.get("action") == "prompt_evolve":
            cluster = row.get("cluster") or {}
            history[(cluster.get("gold"), cluster.get("predicted"))].append(row)
    return history


def _kind_of(row):
    """账本行的编辑类型；老行没记 kind 时按注册表里的编辑说明还原（最早的版本只记了 replace_last_paragraph）。"""
    kind = row.get("kind")
    if kind:
        return kind
    entry = (prompt_registry.load_manifest(PR_DIR).get("versions") or {}).get(row.get("candidate")) or {}
    label = (entry.get("metrics") or {}).get("edit") or ""
    match = re.match(r"L\d+ (\w+):", label)
    if match:
        return match.group(1)
    return LADDER[0][1] if label.startswith("replace_last_paragraph") else label.split(":", 1)[0].strip()


def tried_rungs(history, key):
    """这类失败在账本里已试过的 (级别, 编辑类型)。已退役的编辑类型不计入，腾出的档位可以换新编辑再试。"""
    return {(int(row.get("level") or 0), _kind_of(row)) for row in history.get(key, [])}


def next_rung(history, key):
    """下一档没试过的编辑；返回 (级别, 编辑类型) 或 None（梯子用尽）。"""
    tried = tried_rungs(history, key)
    return next((rung for rung in LADDER if rung not in tried), None)


# 条件全部取自观测里已有的字段：挖"什么条件下哪个动作最优"，写成模型能直接执行的判据
CONDITIONS = (
    ("hidden≤16", lambda o: o["state"]["hidden"] <= 16),
    ("hidden=32", lambda o: o["state"]["hidden"] == 32),
    ("hidden=64", lambda o: o["state"]["hidden"] == 64),
    ("hidden=128", lambda o: o["state"]["hidden"] >= 128),
    ("crash_boost≤6", lambda o: o["state"]["crash_boost"] <= 6),
    ("crash_boost≥12", lambda o: o["state"]["crash_boost"] >= 12),
    ("崩塌类=1", lambda o: len(o.get("crashed") or []) == 1),
    ("崩塌类≥2", lambda o: len(o.get("crashed") or []) >= 2),
)
MIN_RULE_SUPPORT = 3     # 至少 3 组同类观测
MIN_RULE_SHARE = 0.75    # 且其中 ≥75% 该动作最优


def ledger_rules(rows, table, min_support=MIN_RULE_SUPPORT, min_share=MIN_RULE_SHARE):
    """从（切片外）dev 的 gold 观测里挖规则：满足某条件时某动作最优占多数。
    rows 须已按观测组去重；返回 {(gold, predicted): [{when, share, groups, predicted_mean}]}。"""
    by_group = {}
    for row in rows:
        if row["gold_action"]:
            by_group.setdefault(row["_group"], row)
    found = defaultdict(list)
    for gold in ACTIONS:
        for name, predicate in CONDITIONS:
            members = [row for row in by_group.values() if predicate(row["observation"])]
            if len(members) < min_support:
                continue
            hits = [row for row in members if row["gold_action"] == gold]
            if len(hits) / len(members) < min_share:
                continue
            for predicted in ACTIONS:
                if predicted == gold:
                    continue
                losses = [table[(row["_group"], predicted)] for row in hits
                          if (row["_group"], predicted) in table]
                if losses:
                    found[(gold, predicted)].append({
                        "when": name, "share": round(len(hits) / len(members), 2), "groups": len(members),
                        "predicted_mean": round(sum(losses) / len(losses), 4)})
    return found


def table_sentence(key, rules):
    """把挖到的规则写成一句可执行判据（最多两条，控制长度）。"""
    items = sorted((rules or {}).get(key) or [], key=lambda item: (-item["share"], -item["groups"]))[:2]
    if not items:
        return None
    gold, predicted = key
    when = "、".join("%s（%d/%d 组）" % (item["when"], round(item["share"] * item["groups"]), item["groups"])
                    for item in items)
    worst = min(item["predicted_mean"] for item in items)
    return ("实验账本（切片外 dev 反事实）：%s 时 %s 最优；这些观测上选 %s 的平均 ΔF1=%+.4f，应输出 %s。"
            % (when, gold, predicted, worst, gold))


# ----------------------------------------------------------------- 决策校验

def extract_json(text):
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    raw = fenced.group(1) if fenced else text.strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end < 0:
        raise ValueError("no JSON object")
    return json.loads(raw[start:end + 1])


def valid_decision(decision, observation):
    if not isinstance(decision, dict) or decision.get("action") not in ACTIONS:
        raise ValueError("action 不在菜单内")
    action = decision["action"]
    if action == "continue":
        return decision
    weights = decision.get("class_weights")
    if (not isinstance(weights, list) or len(weights) != len(CLASSES)
            or any(isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0
                   for w in weights)):
        raise ValueError("class_weights 必须是 6 个正数")
    if action == "widen_and_reweight":
        hidden, width = decision.get("hidden"), observation["state"]["hidden"]
        if (isinstance(hidden, bool) or not isinstance(hidden, int)
                or not width <= hidden <= 128 or hidden % width):
            raise ValueError("hidden 必须是当前宽度的整数倍且 ≤128")
    return decision


# ----------------------------------------------------------------- LLM 评估

class Evaluator:
    """OpenAI 兼容 / PyTRIO 决策评估；结果按 (提示词 sha, 记录 id) 落盘缓存。"""

    def __init__(self, offline=False):
        self.offline = offline
        self.client = None
        self.ledger = None
        self.cache = {}
        for row in read_jsonl(CACHE):
            self.cache[(row["prompt_sha256"], row["record_id"])] = row
        if offline:
            return
        try:
            from harness.budget import BudgetLedger
            from harness.config import BudgetConfig, LLMConfig
            from harness.llm import LLMClient
        except Exception as exc:  # 依赖缺失时退回纯规则轨
            print("[warn] 无法导入 harness.llm：%s（转 offline）" % exc, flush=True)
            self.offline = True
            return
        cfg = LLMConfig(mode="pytrio")
        self.ledger = BudgetLedger(BudgetConfig(), BUDGET)
        self.client = LLMClient(cfg, self.ledger)
        if not self.client.available:
            print("[warn] LLM 不可用（pytrio 未安装或 mode=off）", flush=True)
            self.client = None

    def decide(self, prompt_text, record):
        """返回 {action, schema_error, raw, tokens, cached}。"""
        key = (sha(prompt_text), record["id"])
        if key in self.cache:
            hit = dict(self.cache[key])
            hit["cached"] = True
            return hit
        if self.client is None or self.offline:
            raise RuntimeError("offline: no LLM evaluator")
        before = self.client.stats()["tokens"]
        observation = {k: v for k, v in record["observation"].items() if not k.startswith("_")}
        raw = self.client.chat(prompt_text, prompt_registry.user_prompt(observation))
        tokens = self.client.stats()["tokens"] - before
        result = {"action": None, "schema_error": "llm_unavailable", "raw": None,
                  "tokens": tokens, "cached": False}
        if raw is None:
            result["schema_error"] = self.client.last_error or "llm_unavailable"
        else:
            result["raw"] = raw[:400]
            try:
                result["action"] = valid_decision(extract_json(raw), observation)["action"]
                result["schema_error"] = ""
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                result["schema_error"] = "%s: %s" % (type(exc).__name__, exc)
        append_jsonl(CACHE, {"prompt_sha256": key[0], "record_id": record["id"], **result})
        self.cache[key] = result
        return result


def budget_guard(evaluator, eval_size, max_candidates):
    """预算账本护栏：剩余 token 不够把候选评完就不开提示词轨（规则轨不花 token，照常跑）。"""
    remaining = evaluator.ledger.remaining()["tokens"]
    need = eval_size * TOKENS_PER_DECISION * max_candidates
    return {"ok": remaining >= need, "remaining_tokens": remaining, "estimated_tokens": need}


def score(results, rows, table):
    """汇总切片指标：accuracy（仅 gold 明确）、期望收益、schema 错误、tokens/决策。"""
    gold = [row for row in rows if row["gold_action"]]
    correct = sum(1 for row in gold if results[row["id"]]["action"] == row["gold_action"])
    utilities, lost = [], []
    for row in gold:
        action = results[row["id"]]["action"]
        got = table.get((row["_group"], action))
        best = max((value for (group, _), value in table.items() if group == row["_group"]), default=None)
        if got is not None:
            utilities.append(got)
        if got is not None and best is not None:
            lost.append(best - got)
    return {
        "records": len(rows), "gold_defined": len(gold),
        "accuracy": round(correct / len(gold), 4) if gold else None,
        "utility_mean": round(sum(utilities) / len(utilities), 5) if utilities else None,
        "utility_loss_mean": round(sum(lost) / len(lost), 5) if lost else None,
        "schema_errors": sum(1 for row in rows if results[row["id"]]["schema_error"]),
        "tokens": sum(results[row["id"]]["tokens"] for row in rows),
        "tokens_per_decision": round(sum(results[row["id"]]["tokens"] for row in rows) / len(rows), 1),
        "llm_calls": sum(0 if results[row["id"]].get("cached") else 1 for row in rows),
        # 动作分布：恒定输出（只给一种动作）说明提示词没有学到区分，accuracy 只是切片的类别先验
        "actions": dict(Counter(results[row["id"]]["action"] for row in rows if results[row["id"]]["action"])),
    }


def constant_policies(rows, table):
    """对照基线：恒选某一动作在切片上的 accuracy / 期望收益。候选若与某个恒定策略打平，
    说明增益只来自切片的类别先验，而不是提示词学到的区分。"""
    gold = [row for row in rows if row["gold_action"]]
    out = {}
    for action in ACTIONS:
        got = [table.get((row["_group"], action)) for row in gold]
        if gold and all(value is not None for value in got):
            out[action] = {"accuracy": round(sum(row["gold_action"] == action for row in gold) / len(gold), 4),
                           "utility_mean": round(sum(got) / len(got), 5)}
    return out


# ----------------------------------------------------------------- 失败聚类

def cluster(rows, results, table):
    groups = defaultdict(lambda: {"count": 0, "lost": 0.0, "records": []})
    for row in rows:
        if not row["gold_action"]:
            continue
        predicted = results[row["id"]]["action"]
        if predicted == row["gold_action"]:
            continue
        observation = row["observation"]
        hidden = observation["state"]["hidden"]
        crashed = len(observation.get("crashed") or [])
        misdirected = sum(item["misdirected"] for item in (observation.get("diagnosis") or {}).values())
        total = sum(item["total"] for item in (observation.get("diagnosis") or {}).values()) or 1
        concentration = round(misdirected / total, 1)
        key = (row["gold_action"], predicted, "hidden<128" if hidden < 128 else "hidden=128",
               "crash=%d" % crashed, "misdirect=%.1f" % concentration)
        got = table.get((row["_group"], predicted))
        best = max((value for (group, _), value in table.items() if group == row["_group"]), default=None)
        entry = groups[key]
        entry["count"] += 1
        entry["lost"] += (best - got) if (got is not None and best is not None) else 0.0
        entry["records"].append(row["id"])
    ranked = sorted(groups.items(), key=lambda item: (-item[1]["lost"], -item[1]["count"], item[0]))
    return [{"gold": key[0], "predicted": key[1], "hidden": key[2], "crash": key[3],
             "misdirect": key[4], "count": value["count"], "lost": round(value["lost"], 5),
             "records": value["records"][:8]}
            for key, value in ranked]


# ----------------------------------------------------------------- 分级单点编辑

EDITS = {
    # gold=widen，模型却只调权重或续训 → 补一条容量判据
    ("widen_and_reweight", "reweight"): (
        "容量判据：崩塌类的验证样本若 ≥90% 被误判为同一类（diagnosis.misdirected/总样本高），"
        "说明现有宽度不足以分离该边界，应直接输出 widen_and_reweight（hidden=min(128, 2×当前宽度)），"
        "而不是只调权重。"),
    ("widen_and_reweight", "continue"): (
        "存在崩塌类时不得输出 continue：即使宏 F1 尚可，崩塌类已触发重训；"
        "若崩塌类误判高度集中于单一去向且当前宽度 < 128，优先 widen_and_reweight。"),
    # gold=reweight，模型却加宽 → 先调权重，避免无效扩容
    ("reweight", "widen_and_reweight"): (
        "扩容不是首选：当当前宽度已 ≥64 或上一轮加宽被回滚时，先输出 reweight，"
        "把崩塌类权重提到其余类的 6 倍以上；只有权重调整仍无效才考虑加宽。"),
    ("reweight", "continue"): (
        "崩塌类存在时不得用 continue 敷衍：先输出 reweight 并给出 6 个类权重，"
        "崩塌类取 base_class_weights 的 3~12 倍。"),
    # gold=continue，模型却激进改动 → 保守
    ("continue", "widen_and_reweight"): (
        "无崩塌类时不要加宽：宽度只增不减且会增加后续成本；crashed 为空时输出 continue。"),
    ("continue", "reweight"): (
        "无崩塌类时不要改权重：crashed 为空时输出 continue，保持当前类权重。"),
}

# L1：把同一条依据改成"先做什么"的硬性程序，放在动作菜单之前
PROCEDURES = {
    ("widen_and_reweight", "reweight"): (
        "决策程序（先做再选动作）：若 crashed 非空且崩塌类的验证样本 ≥90% 流向同一类，"
        "直接输出 widen_and_reweight（hidden=min(128, 2×当前宽度)），不得只调权重。"),
    ("widen_and_reweight", "continue"): (
        "决策程序（先做再选动作）：crashed 非空时禁止输出 continue；"
        "崩塌类误判集中且当前宽度 <128 时输出 widen_and_reweight。"),
    ("reweight", "widen_and_reweight"): (
        "决策程序（先做再选动作）：crashed 非空时默认输出 reweight（宽度不变，崩塌类权重提到其余类的 6 倍以上）；"
        "只有崩塌类验证样本 ≥90% 流向同一类时才升级为 widen_and_reweight。"),
    ("reweight", "continue"): (
        "决策程序（先做再选动作）：crashed 非空时禁止输出 continue，先输出 reweight 并给出 6 个类权重。"),
    ("continue", "widen_and_reweight"): (
        "决策程序（先做再选动作）：先检查 crashed——为空则本轮唯一合法输出是 {\"action\": \"continue\"}；"
        "宽度只增不减，crashed 为空时禁止加宽。"),
    ("continue", "reweight"): (
        "决策程序（先做再选动作）：先检查 crashed——为空则本轮唯一合法输出是 {\"action\": \"continue\"}，"
        "并保持当前类权重。"),
}

# 每类编辑对应的检索词：用来在本地库里找依据，命中已登记 claim 的来源才算证据
QUERIES = {
    ("widen_and_reweight", "reweight"): "network width representational capacity",
    ("widen_and_reweight", "continue"): "concept drift recurrence reweight",
    ("reweight", "widen_and_reweight"): "class-balanced loss effective number of samples",
    ("reweight", "continue"): "focal loss class imbalance",
    ("continue", "widen_and_reweight"): "catastrophic forgetting early stopping",
    ("continue", "reweight"): "catastrophic forgetting fine-tuning stability",
}
CLAIM_MAP = {   # 检索没召回已登记来源时的兜底依据（同样可核验）
    ("widen_and_reweight", "reweight"): ["c-wide-capacity", "c-concept-drift-taxonomy"],
    ("widen_and_reweight", "continue"): ["c-wide-capacity", "c-concept-drift-taxonomy"],
    ("reweight", "widen_and_reweight"): ["c-class-balanced", "c-focal-loss", "c-cb-implementation"],
    ("reweight", "continue"): ["c-class-balanced", "c-focal-loss"],
    ("continue", "widen_and_reweight"): ["c-ewc", "c-early-stopping"],
    ("continue", "reweight"): ["c-ewc"],
    RULE_KEY: ["c-class-balanced", "c-cb-implementation"],
}


def propose_edit(text, top, level=0, rules=None):
    """按账本分级做一处编辑，返回 (新全文, 编辑说明, 级别) 或 (None, 原因, 级别)。长度增幅 ≤30%。"""
    key = (top["gold"], top["predicted"])
    addition = EDITS.get(key)
    if not addition:
        return None, "no edit template for %s -> %s" % key, level
    paragraphs = [p for p in text.strip().split("\n\n") if p.strip()]
    if len(paragraphs) < 2:
        return None, "prompt has fewer than 2 paragraphs", level
    if level == 0:
        last = paragraphs[-1]
        if addition in last:
            return None, "edit already present", level
        paragraphs[-1] = last.rstrip() + ("\n" if last.rstrip().endswith("。") else "") + addition
        why = "L0 append_rule: %s -> %s" % key
    elif level == 1:
        procedure = PROCEDURES[key]
        if any(procedure in paragraph for paragraph in paragraphs):
            return None, "procedure already present", level
        paragraphs.insert(1, procedure)
        why = "L1 front_load_procedure: %s -> %s" % key
    elif level == 2:
        sentence = table_sentence(key, rules)
        if not sentence:
            return None, "no ledger rules for %s -> %s" % key, level
        if any(sentence in paragraph for paragraph in paragraphs):
            return None, "ledger rules already present", level
        paragraphs.insert(1, sentence)
        why = "L2 inject_decision_table: %s -> %s" % key
    else:
        return None, "unknown edit level %d" % level, level
    candidate = "\n\n".join(paragraphs) + "\n"
    if len(candidate) > len(text) * (1 + MAX_CHARS_GROWTH):
        return None, "edit grows prompt by more than %.0f%%" % (MAX_CHARS_GROWTH * 100), level
    return candidate, why, level


def _registered(candidate_text):
    return [name for name, entry in (prompt_registry.load_manifest(PR_DIR).get("versions") or {}).items()
            if entry.get("sha256") == sha(candidate_text)]


def evidence_for(key, kb, root=None):
    """按失败类型检索本地库，只保留能对应到已登记 claim 的来源——每条都能被 verify_prompt_sources 复算。"""
    claims = []
    path = (Path(root) if root else PR_DIR) / "sources.json"
    if path.exists():
        try:
            claims = json.loads(path.read_text(encoding="utf-8")).get("claims", [])
        except json.JSONDecodeError:
            claims = []
    sources = {hit["source"] for hit in kb.search(QUERIES.get(key, "model drift"), k=6, task="method", max_chars=1300)}
    picked = ([claim for claim in claims if claim.get("corpus_source") in sources]
              or [claim for claim in claims if claim.get("id") in CLAIM_MAP.get(key, ())])
    return [{"source": claim["corpus_source"], "title": claim["claim"][:80], "claim": claim["id"]}
            for claim in picked]


def set_claims_used(version, claim_ids, root=None):
    """采纳后才把 claim 的 used_in 指向该版本；被拒版本不写，避免"未过门禁却声称有依据"。"""
    path = (Path(root) if root else PR_DIR) / "sources.json"
    if not path.exists():
        return
    spec = json.loads(path.read_text(encoding="utf-8"))
    for claim in spec.get("claims", []):
        if claim.get("id") in claim_ids:
            claim["used_in"] = version
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def release_claims(version, root=None):
    """回滚时解除 claim 与该版本的绑定；used_in 只指向已采纳且未回滚的版本。"""
    path = (Path(root) if root else PR_DIR) / "sources.json"
    if not path.exists():
        return
    spec = json.loads(path.read_text(encoding="utf-8"))
    for claim in spec.get("claims", []):
        if claim.get("used_in") == version:
            claim["used_in"] = None
    path.write_text(json.dumps(spec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- 规则轨

def rule_candidates(rows, table):
    """失败聚类派生的规则 + 账本阈值搜索的规则；在全量 dev 上按反事实收益与现有规则对比。"""
    def baseline(observation):
        return "widen_and_reweight" if observation.get("crashed") else "continue"

    def concentration(observation):
        diagnosis = observation.get("diagnosis") or {}
        total = sum(item["total"] for item in diagnosis.values()) or 1
        return sum(item["misdirected"] for item in diagnosis.values()) / total

    def capacity(observation):
        if observation.get("crashed") and observation["state"]["hidden"] < 128 and concentration(observation) >= 0.5:
            return "widen_and_reweight"
        return "reweight" if observation.get("crashed") else "continue"

    def conservative(observation):
        return "reweight" if observation.get("crashed") else "continue"

    def searched(threshold, width):
        def rule(observation):
            if (observation.get("crashed") and observation["state"]["hidden"] < width
                    and concentration(observation) >= threshold):
                return "widen_and_reweight"
            return "reweight" if observation.get("crashed") else "continue"
        return rule

    def utility(rule):
        values = []
        for row in rows:
            got = table.get((row["_group"], rule(row["observation"])))
            if got is not None:
                values.append(got)
        return round(sum(values) / len(values), 5) if values else None

    rules = [
        {"id": "rule-baseline", "action": "crashed->widen, else continue", "status": "active"},
        {"id": "rule-capacity",
         "action": "crashed & hidden<128 & misdirect>=0.5 -> widen; crashed -> reweight; else continue",
         "status": "candidate"},
        {"id": "rule-conservative", "action": "crashed -> reweight; else continue", "status": "candidate"},
    ]
    functions = [baseline, capacity, conservative]
    # 账本搜索：误判集中度阈值 × 宽度上限共 6 个候选，全部用 dev 反事实收益定胜负
    for threshold in (0.3, 0.5, 0.7):
        for width in (64, 128):
            rules.append({
                "id": "rule-search-c%02d-w%d" % (int(threshold * 10), width),
                "action": "crashed & hidden<%d & misdirect>=%.1f -> widen; crashed -> reweight; else continue"
                          % (width, threshold),
                "status": "candidate",
                "searched": {"misdirect_threshold": threshold, "max_hidden": width},
            })
            functions.append(searched(threshold, width))
    for rule, function in zip(rules, functions):
        rule["dev_utility_mean"] = utility(function)
    return rules


# ----------------------------------------------------------------- 末端质检

def verify_and_guard(start_version):
    """闭环末端的专业性质检；本轮若有采纳而引证不成立，active 回滚到本轮起点并解绑 claim。"""
    result = verify_prompt_sources.verify()
    ok = result["failed"] == 0
    active = prompt_registry.load_manifest(PR_DIR)["active"]
    rolled = False
    if not ok and active != start_version:
        prompt_registry.activate(start_version, root=PR_DIR,
                                 credential=prompt_registry.make_credential(
                                     start_version, "rollback", "source_verify",
                                     "引证质检不成立，回滚到本轮起点",
                                     reason="; ".join(result["problems"][:3]) or "source verification failed",
                                     verification=prompt_registry.rollback_verification(start_version, root=PR_DIR)))
        prompt_registry.record_metrics(active, {"rolled_back": {"at": now(), "reason": "source verification failed"}},
                                       root=PR_DIR)
        release_claims(active)
        rolled = True
        append_jsonl(LEDGER, {"ts": now(), "action": "prompt_rollback", "from": active, "to": start_version,
                              "reason": "source verification failed", "problems": result["problems"]})
    append_jsonl(LEDGER, {"ts": now(), "action": "source_verify", "status": "ok" if ok else "failed",
                          "problems": result["problems"], "active": start_version if rolled else active})
    return {"ok": ok, "problems": result["problems"], "rolled_back": rolled,
            "claims": result["claims"], "passed": result["passed"]}


def next_version_name(current_version, root=None):
    """v1 -> v2；若 v2 已存在则退回 v2-g1、v2-g2…，绝不覆盖已登记版本。"""
    match = re.match(r"v(\d+)", current_version)
    base = "v%d" % ((int(match.group(1)) + 1) if match else 1)
    existing = prompt_registry.load_manifest(root or PR_DIR).get("versions") or {}
    name, suffix = base, 0
    while name in existing:
        suffix += 1
        name = "%s-g%d" % (base, suffix)
    return name


# ----------------------------------------------------------------- 主流程

def _emit(summary):
    """收尾摘要：stdout 最后一行是单行 ASCII JSON，供 knowledge.evolve 跨进程解析。"""
    print(json.dumps(summary))
    return 0


def channel_of(argv):
    """--channel submission 时转交 evolve_submission；缺省仍是 decision（旧动作空间）。"""
    argv = list(sys.argv[1:] if argv is None else argv)
    for index, item in enumerate(argv):
        if item == "--channel" and index + 1 < len(argv):
            return argv[index + 1], argv
        if item.startswith("--channel="):
            return item.split("=", 1)[1], argv
    return "decision", argv


def run(argv=None):
    channel, argv = channel_of(argv)
    if channel == "submission":
        import evolve_submission

        return evolve_submission.run(argv)
    if channel != "decision":
        raise SystemExit("unknown prompt channel: %r" % channel)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-size", type=int, default=20)
    parser.add_argument("--max-generations", type=int, default=2)
    parser.add_argument("--offline", action="store_true", help="不调 LLM，只做规则轨与专业性质检")
    parser.add_argument("--force", action="store_true", help="忽略触发指纹，强制重跑")
    parser.add_argument("--root", default=None, help="工作区根目录（缺省为本仓库）")
    parser.add_argument("--channel", choices=("decision",), default="decision", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.root:
        use_root(args.root)
        verify_prompt_sources.use_root(args.root)

    REPORTS.mkdir(parents=True, exist_ok=True)
    current_fp = fingerprints()
    due, changed = trigger_due(current_fp, args.force)
    if not due:
        return _emit({"status": "skipped", "reason": "nothing changed since last evolution",
                      "active": current_fp["active"], "fingerprints": current_fp})
    print("[trigger] due: %s | active=%s" % (", ".join(changed), current_fp["active"]), flush=True)

    rows = load_bench()
    dev = [row for row in rows if row["split"] == "dev"]
    test = [row for row in rows if row["split"] == "test"]
    table, best = delta_table(rows)
    slice_rows, frozen = freeze_slice(dev, args.eval_size)
    slice_groups = {row["_group"] for row in slice_rows}
    print("[bench] total=%d dev=%d test=%d slice=%d(gold=%d) groups=%d"
          % (len(rows), len(dev), len(test), len(slice_rows), frozen["gold_defined"], len(best)), flush=True)

    evaluator = Evaluator(offline=args.offline)
    kb = KnowledgeBase.load(KB_DIR)
    history = load_history()
    # 规则只从"切片外的 dev"里挖：评估切片所在观测组不参与，避免把评分集的规律写进提示词
    mined = ledger_rules([row for row in dev if row["_group"] not in slice_groups], table)
    start = prompt_registry.load(root=PR_DIR)

    def next_rung_label(key):
        rung = next_rung(history, key)
        return "L%d %s" % rung if rung else "exhausted"

    report = {"created_at": now(),
              "trigger": {"changed": changed, "fingerprints": current_fp},
              "bench": {"rows": len(rows), "dev": len(dev), "test": len(test), "slice": frozen},
              "active": start["version"], "generations": [],
              "strategy": {"ledger_history": {"%s->%s" % key: len(attempts) for key, attempts in history.items()},
                           "next_rung": {"%s->%s" % key: next_rung_label(key)
                                         for key in set(history) | set(QUERIES)},
                           "ledger_rules(out_of_slice_dev)": {"%s->%s" % key: value
                                                              for key, value in mined.items()}},
              "rule_track": None}
    print("[strategy] history=%s next_rung=%s" % (report["strategy"]["ledger_history"],
                                                 {k: v for k, v in report["strategy"]["next_rung"].items()
                                                  if v != "exhausted"}), flush=True)

    # ---- 规则轨（不依赖 LLM） ----
    rules = rule_candidates(dev, table)
    ranked_rules = sorted([r for r in rules if r["status"] != "active"],
                          key=lambda r: (r["dev_utility_mean"] is None, -(r["dev_utility_mean"] or 0)))
    base = next(r for r in rules if r["id"] == "rule-baseline")
    winner = ranked_rules[0] if ranked_rules else None
    promoted = bool(winner and winner["dev_utility_mean"] is not None and base["dev_utility_mean"] is not None
                    and winner["dev_utility_mean"] > base["dev_utility_mean"] + 1e-6)
    if winner:
        winner["status"] = "candidate" if promoted else "rejected"
    for rule in rules:
        if rule["id"] != "rule-baseline" and rule is not winner:
            rule["status"] = "rejected"
    rule_evidence = evidence_for(RULE_KEY, kb)
    RULES.write_text(json.dumps({"format": "harness.decision-rules.v1", "updated_at": now(),
                                 "basis": {"bench_sha256": current_fp["bench_sha256"],
                                           "knowledge_digest": current_fp["knowledge_digest"]},
                                 "rules": rules, "evidence": rule_evidence}, ensure_ascii=False, indent=2) + "\n",
                     encoding="utf-8")
    report["rule_track"] = {"baseline_utility": base["dev_utility_mean"],
                            "winner": winner["id"] if winner else None,
                            "winner_utility": winner["dev_utility_mean"] if winner else None,
                            "promoted_to_candidate": promoted, "evidence": rule_evidence,
                            "searched": [r for r in rules if "searched" in r]}
    append_jsonl(LEDGER, {"ts": now(), "action": "rule_evolve", "status": winner["status"] if winner else "none",
                          "rule": winner["id"] if winner else None,
                          "dev_utility": winner["dev_utility_mean"] if winner else None,
                          "baseline_utility": base["dev_utility_mean"],
                          "evidence": [e["source"] for e in rule_evidence]})
    print("[rules] baseline=%s winner=%s(%s) promoted=%s"
          % (base["dev_utility_mean"], winner["id"] if winner else None,
             winner["dev_utility_mean"] if winner else None, promoted), flush=True)

    # ---- 提示词轨 ----
    guard = budget_guard(evaluator, len(slice_rows), 3 * max(1, args.max_generations)) if evaluator.ledger else None
    if evaluator.client is None:
        report["prompt_track"] = {"status": "blocked",
                                  "reason": "offline" if args.offline else "no LLM evaluator (pytrio unavailable)"}
    elif guard is not None and not guard["ok"]:
        report["prompt_track"] = {"status": "blocked", "reason": "budget guard", "guard": guard}
    if "prompt_track" in report:
        # 未真正评估：不消费触发，等下次有模型/有预算再跑
        report["source_verify"] = verify_and_guard(start["version"])
        (REPORTS / "rules_latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
        blocked = report["prompt_track"]
        summary = {"status": "offline" if args.offline else "blocked", "reason": blocked["reason"],
                   "rule_winner": report["rule_track"]["winner"], "source_verify": report["source_verify"],
                   "active": start["version"]}
        if "guard" in blocked:
            summary["guard"] = blocked["guard"]
        return _emit(summary)

    current = start
    current_results = {row["id"]: evaluator.decide(current["text"], row) for row in slice_rows}
    current_score = score(current_results, slice_rows, table)
    if current_score["schema_errors"] == len(slice_rows):
        report["prompt_track"] = {"status": "blocked", "reason": "LLM 全部调用失败：%s" % (
            next(iter(current_results.values()))["schema_error"])}
        (REPORTS / "latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return _emit({"status": "blocked", "reason": report["prompt_track"]["reason"],
                      "active": start["version"]})
    # active 版本的基线指标回填注册表（只补 metrics，不动正文）
    entry = prompt_registry.load_manifest(PR_DIR)["versions"].get(current["version"]) or {}
    if not (entry.get("metrics") or {}).get("decision_bench"):
        prompt_registry.record_metrics(current["version"], {"decision_bench": dict(current_score, evaluated_at=now())},
                                       root=PR_DIR)
    print("[eval] %s %s" % (current["version"], json.dumps(current_score, ensure_ascii=False)), flush=True)

    for generation in range(1, args.max_generations + 1):
        clusters = cluster(slice_rows, current_results, table)
        if not clusters:
            print("[gen %d] no failures left on slice" % generation, flush=True)
            break
        candidates_tried = []
        adopted = None
        for top in clusters[:3]:
            key = (top["gold"], top["predicted"])
            candidate_text = why = kind = None
            level = 0
            rung = next_rung(history, key)
            # 同类失败从账本记到的下一档开始试；与已登记版本同文（或挖不出规则）则再升一档
            while rung is not None:
                level, kind = rung
                candidate_text, why, level = propose_edit(current["text"], top, level, mined)
                same = _registered(candidate_text) if candidate_text is not None else []
                if candidate_text is not None and not same:
                    break
                if same:
                    why = "identical to %s" % same[0]
                history[key].append({"status": "rejected", "kind": kind, "level": level, "duplicate": True})
                candidate_text, rung = None, next_rung(history, key)
            if candidate_text is None:
                candidates_tried.append({"cluster": top, "level": level,
                                        "skipped": "edit ladder exhausted (%s)" % why})
                continue
            evidence = evidence_for(key, kb)
            claim_ids = [item["claim"] for item in evidence]
            name = next_version_name(current["version"])
            results = {row["id"]: evaluator.decide(candidate_text, row) for row in slice_rows}
            candidate_score = score(results, slice_rows, table)
            gain_acc = (candidate_score["accuracy"] or 0) - (current_score["accuracy"] or 0)
            gain_util = (candidate_score["utility_mean"] or 0) - (current_score["utility_mean"] or 0)
            token_ratio = (candidate_score["tokens_per_decision"] or 1) / max(1.0, current_score["tokens_per_decision"] or 1)
            passes = (gain_acc >= MIN_ACCURACY_GAIN or gain_util >= MIN_UTILITY_GAIN) \
                and candidate_score["schema_errors"] <= current_score["schema_errors"] \
                and token_ratio <= MAX_TOKEN_RATIO
            # 冻结期只登记候选：与提交通道同一口径，切换 active 一律拒绝
            frozen = prompt_registry.is_frozen(PR_DIR)
            would_pass = passes
            passes = passes and not frozen
            metrics = {"parent": current["version"], "candidate": name, "dev_slice": candidate_score,
                       "parent_slice": current_score, "gain_accuracy": round(gain_acc, 4),
                       "gain_utility": round(gain_util, 5), "token_ratio": round(token_ratio, 3),
                       "gate": {"min_accuracy_gain": MIN_ACCURACY_GAIN, "min_utility_gain": MIN_UTILITY_GAIN,
                                "max_token_ratio": MAX_TOKEN_RATIO, "passed": passes,
                                "would_pass": would_pass, "frozen": frozen},
                       "cluster": top, "edit": why, "level": level, "claims": claim_ids,
                       "evidence": [item["source"] for item in evidence]}
            prompt_registry.register(name, candidate_text, parent=current["version"],
                                     changelog="失败聚类 %s→%s（%d 条，损失 %.4f）：%s；依据 %s；%s"
                                               % (top["gold"], top["predicted"], top["count"], top["lost"], why,
                                                  ",".join(claim_ids) or "none",
                                                  "采纳" if passes else
                                                  "候选池线索（冻结中，不改 active）" if would_pass else "拒绝（未过门禁）"),
                                     metrics=metrics, activate=passes, root=PR_DIR)
            if passes:
                set_claims_used(name, claim_ids)
            outcome_status = "adopted" if passes else ("candidate" if would_pass else "rejected")
            history[key].append({"status": outcome_status, "candidate": name,
                                 "level": level, "kind": kind})
            ledger_row = {"ts": now(), "action": "prompt_evolve", "status": outcome_status,
                          "parent": current["version"], "candidate": name, "level": level, "kind": kind,
                          "gain_accuracy": round(gain_acc, 4), "gain_utility": round(gain_util, 5),
                          "token_ratio": round(token_ratio, 3),
                          "cluster": {k: top[k] for k in ("gold", "predicted", "count", "lost")},
                          "claims": claim_ids, "evidence": [item["source"] for item in evidence]}
            append_jsonl(LEDGER, ledger_row)
            candidates_tried.append(metrics)
            print("[gen %d] %s <- %s L%d acc=%s util=%s dacc=%+.4f dutil=%+.5f tokens=%.2fx -> %s"
                  % (generation, name, current["version"], level, candidate_score["accuracy"],
                     candidate_score["utility_mean"], gain_acc, gain_util, token_ratio,
                     "ADOPTED" if passes else "rejected"), flush=True)
            if passes:
                adopted = {"version": name, "text": candidate_text, "score": candidate_score, **metrics}
                break
        report["generations"].append({"generation": generation, "parent": current["version"],
                                       "clusters": clusters[:5], "tried": candidates_tried,
                                       "adopted": adopted["version"] if adopted else None})
        if not adopted:
            break
        current = {"version": adopted["version"], "text": adopted["text"], "sha256": sha(adopted["text"])}
        current_results = {row["id"]: evaluator.decide(current["text"], row) for row in slice_rows}
        current_score = adopted["score"]

    remaining = cluster(slice_rows, current_results, table)
    # 到顶：切片上仍有失败，且每类失败的 L0/L1/L2 都已被拒 → 提示词轨无路可走，应转决策模型 SFT
    report["exhausted"] = bool(remaining) and all(
        next_rung(history, (item["gold"], item["predicted"])) is None for item in remaining)
    report["final"] = {"active": prompt_registry.load_manifest(PR_DIR)["active"],
                       "score": current_score, "test_sealed": len(test),
                       "constant_policies": constant_policies(slice_rows, table)}
    report["source_verify"] = verify_and_guard(start["version"])
    # 切片已无失败或已到顶才算消费触发；还有没试过的编辑档位时记 pending，下次触发继续升级。
    # 指纹必须收尾时重新采集：本轮采纳会改 active，开跑时的指纹已过期。
    save_trigger(fingerprints(), "ran" if not remaining or report["exhausted"] else "pending",
                 report["final"]["active"])
    (REPORTS / "latest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / ("gen-%02d.json" % len(report["generations"]))).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if report["exhausted"]:
        print("[ceiling] 三级编辑均被拒：提示词轨到顶，应转决策模型 SFT（W3）", flush=True)
    return _emit({"status": "ran", "active": report["final"]["active"], "start": start["version"],
                  "adopted": [g["adopted"] for g in report["generations"] if g.get("adopted")],
                  "score": current_score, "exhausted": report["exhausted"],
                  "rule_winner": report["rule_track"]["winner"], "source_verify": report["source_verify"]})


if __name__ == "__main__":
    raise SystemExit(run())
