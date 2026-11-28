"""官方提交提示词（prompts/submission）的可验证自进化：自动晋升与回滚。

与 decision 通道（evolve_prompts.py）同一套闭环，但评估对象是"从父检查点续训"的提交决策（plan/select 两段式）：
0. 触发：提交账本（state/experiments.jsonl 里 stage=submission_round 的行）、检索库、基准 sha、
   active 版本任一变化才重跑（指纹落盘），否则直接跳过不花 token；
1. 用 active 提示词在 benchmarks/submission/bench.jsonl 的 dev 切片上回放——请求体与
   contest_submission.train 发给模型的完全一致（_plan_request → 训练结局用基准曲线折算 → _select_request），
   两次回复都按生产口径严格校验（_plan / _selection），按 agent 最终取舍的公开指标计分；
2. 把没拿到该状态最优取舍的记录按（数据线, 失败类型）聚类：该训练却跳过、该采用却回滚、采用更差的候选、
   方案没覆盖最优档位（轮数/学习率/批大小/截顶/分组均衡/取档方式）、格式错误；
3. 按账本分级做一处编辑：L0 末段追加判据 → L1 前置决策程序 → L2 注入切片外 dev 的反事实统计；
   同类失败每被拒一次升一级，三级用尽即记"到顶"；
4. 候选在同一 dev 切片重放：最优命中率 +≥5pt 或归一化收益 +≥0.05，且另一项不下降、schema 错误不增、
   方案阶段 tokens/决策 ≤1.2×（取舍阶段的 token 不计：skip 只调一次、做试验调两次，与提示词长短无关）
   才登记并自动晋升为 active，否则登记为 rejected，active 不变；
5. 末端质检：本轮有采纳而引证不成立（语料被改、关键词对不上），active 自动回滚到本轮起点，
   并解除依据绑定；全部结论写 knowledge_ledger，提示词版本写注册表（禁止原地改）。

test 切片全程封存，不参与任何选择。这里的门禁只作用于提示词版本，不是逐轮决策的自动闸门：
每轮试哪些配置、最终选哪个产物，仍完全由 agent 决定。

提示词按数据线分目录（prompts/submission/A|B|C/ 各一份注册表与 sources.json）：三线的门禁、晋升、回滚、
触发指纹与报告互相独立，某条线的失败只改这条线的提示词。

用法
    python tools/evolve_prompts.py --channel submission              # 有变化才跑；A/B/C 依次各跑一遍
    python tools/evolve_prompts.py --channel submission --line A     # 只跑 A 线
    python tools/evolve_prompts.py --channel submission --force      # 忽略触发指纹
    python tools/evolve_prompts.py --channel submission --offline    # 只做质检，不调 LLM
"""
import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

import contest_submission as cs  # noqa: E402
import build_submission_bench as bsb  # noqa: E402
import evolve_prompts as ep  # noqa: E402
import prompt_gate as pg  # noqa: E402
import prompt_registry as pr  # noqa: E402
import verify_prompt_sources as vs  # noqa: E402
from knowledge_base.retriever import KnowledgeBase  # noqa: E402

CHANNEL = "submission"
LINES = ("A", "B", "C")
PARENT = "parent"
SYSTEM = "只回复一个 JSON 对象，不要解释，不要 Markdown 代码块。"
MIN_BEST_RATE_GAIN = 0.05    # 门禁：dev 最优命中率 +5pt 或归一化收益 +0.05
MIN_UTILITY_GAIN = 0.05
MAX_TOKEN_RATIO = 1.2
MIN_FLIPS = pg.MIN_FLIPS          # 至少 3 条 dev 记录翻转才允许改 active
MIN_CLUSTER_ROWS = pg.MIN_CLUSTER_ROWS   # 触发编辑的失败聚类至少 2 条记录
# 提交提示词正文很短，一条判据就超过 30%；这里限制单次编辑至多让正文翻倍，
# 实际长度仍受 tokens/决策 ≤1.2× 的门禁约束。
MAX_CHARS_GROWTH = 1.0
EVOLVE_ACTION = "submission_prompt_evolve"
MIN_STATS_SUPPORT = 3         # L2 注入的统计至少要来自切片外 3 个父状态
DEFAULT_EVAL_SIZE = 5        # 每条线的 dev 评估切片：A/B/C 各 8 个 dev 状态，缺省留 3 个在切片外供 L2 挖统计
TOLERANCE = 1e-9


def use_line(line):
    """切到某条线（A/B/C）：注册表、触发指纹、报告文件名都落在这条线下。
    None = 不分线（只用于给合并注册表做对照评分）。"""
    global LINE, PR_DIR, TRIGGER
    LINE = line
    PR_DIR = ROOT / "prompts" / "submission"
    if line:
        PR_DIR = PR_DIR / line
    TRIGGER = REPORTS / ("trigger_submission-%s.json" % line if line else "trigger_submission.json")


def use_root(root):
    """把全部读写路径切到指定根目录（缺省为本仓库根；测试与多工作区用）。"""
    global ROOT, KB_DIR, BENCH, CACHE, REPORTS, LEDGER, BUDGET, SUBMISSION_LEDGER, FREEZE
    ROOT = Path(root)
    KB_DIR = ROOT / "knowledge_base"
    BENCH = ROOT / "benchmarks" / "submission" / "bench.jsonl"
    CACHE = ROOT / "artifacts" / "prompt_evolution" / "cache.jsonl"
    REPORTS = ROOT / "state" / "prompt_evolution"
    LEDGER = ROOT / "state" / "knowledge_ledger.jsonl"
    BUDGET = ROOT / "state" / "budget.jsonl"
    SUBMISSION_LEDGER = ROOT / "state" / "experiments.jsonl"
    FREEZE = REPORTS / "evolve_freeze.json"
    use_line(LINE)


def freeze_active():
    """冻结期间只登记候选与分数，任何候选都不改 active（规则落地/实验验证期间用）。

    状态以知识账本记账 + 文件存在性与 sha 校验为准：文件缺失、被改或与账本失配都判异常
    （删除文件不再等于解冻），冻结/解冻只能走 --freeze / --unfreeze 显式记账路径。
    """
    return pr.is_frozen(ROOT)


def report_name(stem):
    """这条线的报告文件名（submission_latest-A.json）；不分线时沿用原名。"""
    return "%s-%s.json" % (stem, LINE) if LINE else "%s.json" % stem


LINE = None
use_root(ROOT)


# ----------------------------------------------------------------- 基准

def option_key(value):
    return json.dumps(value, sort_keys=True)


def load_bench():
    rows = ep.read_jsonl(BENCH)
    if LINE:                      # 只回放本线的父状态
        rows = [row for row in rows if row.get("dataset_key") == LINE]
    if not rows:
        raise SystemExit("benchmarks/submission/bench.jsonl 为空：先跑 tools/build_submission_bench.py")
    # 基准是按某一版决策空间（白名单 + 默认值 + 取档方式 + 轮内预算）算的反事实；空间一变，旧结局不再代表"当时选它会得到什么"
    if {row.get("space_sha256") for row in rows} != {bsb.space_digest()}:
        raise SystemExit("提交基准与当前决策空间不一致（benchmarks/submission 由旧版 ALLOWED/DEFAULTS/SELECTION/BUDGET 构建）："
                         "先重建 py tools\\build_submission_bench.py")
    if not (hasattr(cs, "_plan") and hasattr(cs, "_selection") and hasattr(cs, "_plan_request")):
        raise SystemExit("contest_submission 的决策协议已变化：提交自进化的回放依赖两段式 _plan_request/_plan/_select_request/_selection，"
                         "需要按新协议重写评估器（tools/evolve_submission.py）")
    # 逐 epoch 曲线折算出每个 (配置, 轮数, 取档方式) 档位的结局，口径与 _run_trial 一致
    for row in rows:
        row["outcomes"] = bsb.outcomes_from(row["curves"], row["dataset_key"])
    return rows


def gain(record, value):
    """统一成越大越好。"""
    return value if record["direction"] == "higher" else -value


def value_table(record):
    """本轮所有可选结局：父产物、既有产物、预算内的每条单试验配置（不含 hidden）。"""
    return {**record["outcomes"], PARENT: record["parent_metric"],
            **{item["artifact_id"]: item["metric"] for item in record["earlier"]}}


def utility(record, value):
    """归一化收益：1 = 该状态下最好的选择（含保持父产物/选回既有产物），0 = 最差；全部打平时记 1。"""
    values = [gain(record, item) for item in value_table(record).values()]
    best, worst = max(values), min(values)
    if best - worst <= TOLERANCE:
        return 1.0
    return (gain(record, value) - worst) / (best - worst)


def parent_stub(record):
    """_plan_request / _plan 只用到父模型的 hidden、输入/输出宽度、已训轮数与步数（算可扩宽档位与 epoch 开销）。"""
    shape = record["parent_shape"]
    return SimpleNamespace(meta={"hidden": shape["hidden"], "epochs": shape["epochs"], "steps": shape["steps"],
                                 "paths": [None] * shape["features"], "classes": [None] * shape["outputs"]})


def selection_value(record, choice, trials):
    if choice == PARENT:
        return record["parent_metric"]
    if choice.startswith("trial:"):
        return next(item["metric"] for item in trials if choice == "trial:%d" % item["index"])
    return next(item["metric"] for item in record["earlier"] if item["artifact_id"] == choice)


def play(ask, prompt_text, record, mark=None):
    """在基准记录上回放一轮。ask(system, messages, max_tokens) 返回模型原始回复（None = 调用失败）。

    与生产走同一条路径 contest_submission._ask_validated：第一次调用定方案（_plan 校验）；试验的公开指标
    由基准曲线按生产口径折算；第二次调用定取舍（_selection 校验）。回复无效或越界时，把校验错误原文
    回给模型重问一次，仍不通过才算 schema 错误——不给回放比生产少一次机会，也不多做任何修补。
    mark("plan") 在方案阶段结束时调一次，调用方据此把方案阶段与取舍阶段的 token 分开记。
    """
    key = record["dataset_key"]
    context = {**record["context"], "parent": parent_stub(record)}
    earlier = context["earlier"]
    result = {"plan": None, "select": None, "trials": [], "schema_error": "", "unscored": "", "raw": None,
              "value": None, "utility": None, "reasks": 0, "calls": 0}
    seen = []

    def model_call(messages, max_tokens, temperature, enable_thinking):
        text = ask(SYSTEM, messages, max_tokens)
        seen.append(text)
        return SimpleNamespace(text=text)

    def validated(request, check, phase):
        """返回 (全部回执, 校验结果)；两次都不过时返回 (None, None) 并写 schema_error。"""
        try:
            return cs._ask_validated(model_call, request, check, 512)
        except ValueError as exc:
            result["schema_error"] = phase + (": llm_unavailable" if seen[-1] is None else ": %s" % exc)
            return None, None
        finally:
            result["calls"] = len(seen)

    plan_receipts, plan = validated(
        cs._plan_request(prompt_text, **context), lambda text: cs._plan(text, key, parent_stub(record), [PARENT] + earlier),
        "plan")
    if plan is None:
        return result
    result.update(plan=plan, raw=plan_receipts[-1].text[:400], reasks=len(plan_receipts) - 1)
    if mark is not None:
        mark("plan")
    if plan["action"] == "skip":
        choice = plan["select"]
    else:
        trials = []
        for index, trial in enumerate(plan["trials"], start=1):
            curve = record["curves"].get(bsb.curve_key(trial))
            value = bsb.outcome(curve, trial["epochs"], trial["selection"], record["direction"]) if curve else None
            trials.append({"index": index, "config": trial, "metric": value,
                           "training_seconds": curve["epoch_seconds"] * trial["epochs"] if curve else None})
        result["trials"] = trials
        if any(item["metric"] is None for item in trials):
            # 扩宽（hidden）试验不在基准内，没有反事实结局：不计分，也不算失败
            result["unscored"] = "hidden_trial"
            return result
        options = [PARENT] + ["trial:%d" % item["index"] for item in trials] + earlier
        select_receipts, choice = validated(
            cs._select_request(
                key=key, round_index=context["round_index"], metric=context["metric"], direction=context["direction"],
                parent_id=context["parent_id"], parent_metric=context["parent_metric"],
                trials=trials, earlier=earlier, options=options),
            lambda text: cs._selection(text, options), "select")
        if choice is None:
            return result
        result["reasks"] += len(select_receipts) - 1
    result.update(select=choice, value=selection_value(record, choice, result["trials"]))
    result["utility"] = utility(record, result["value"])
    return result


def is_best(result):
    return result["utility"] is not None and result["utility"] >= 1 - TOLERANCE


def score(results, rows):
    utilities = [results[row["id"]]["utility"] for row in rows if results[row["id"]]["utility"] is not None]
    tokens = sum(results[row["id"]].get("tokens") or 0 for row in rows)
    plan = [results[row["id"]].get("plan_tokens") for row in rows]
    return {
        "records": len(rows),
        "best_rate": round(sum(1 for row in rows if is_best(results[row["id"]])) / len(rows), 4),
        "utility_mean": round(sum(utilities) / len(utilities), 5) if utilities else None,
        "schema_errors": sum(1 for row in rows if results[row["id"]]["schema_error"]),
        # 校验失败后回给模型重问的次数（与生产一致，每阶段最多一次）
        "reasks": sum(results[row["id"]].get("reasks") or 0 for row in rows),
        "unscored": sum(1 for row in rows if results[row["id"]]["unscored"]),
        # 扩宽（hidden）试验不在基准内：算未命中，但数量单独报出来，不与真正的决策失误混在一起
        "unscored_hidden": sum(1 for row in rows if results[row["id"]]["unscored"] == "hidden_trial"),
        "skips": sum(1 for row in rows if (results[row["id"]]["plan"] or {}).get("action") == "skip"),
        "rolls": sum(1 for row in rows if results[row["id"]]["select"] == PARENT),
        "tokens": tokens, "tokens_per_decision": round(tokens / len(rows), 1),
        # 方案阶段的 token：任何一条记录没分开记就是 None，比例退回总 token（见 token_ratio）
        "plan_tokens_per_decision": round(sum(plan) / len(rows), 1) if all(
            item is not None for item in plan) else None,
        "llm_calls": sum(results[row["id"]].get("calls") or 0 for row in rows),
        # 取舍分布：恒定输出说明提示词没有学到区分，best_rate 只是切片的先验
        "choices": dict(Counter("%s:%s" % (row["dataset_key"], label_of(results[row["id"]])) for row in rows)),
    }


def token_growth(candidate_score, current_score):
    """提示词变长的代价：只用方案阶段的 token。取舍阶段多一次调用、内容是试验结果，与提示词长短无关；
    skip 的决策只有方案阶段，按总 token 算会把'不 skip'的候选天然判成 1.3 倍。"""
    left, right = candidate_score.get("plan_tokens_per_decision"), current_score.get("plan_tokens_per_decision")
    if left is None or right is None:
        left, right = candidate_score.get("tokens_per_decision"), current_score.get("tokens_per_decision")
    return (left or 1) / max(1.0, right or 1)


def label_of(result):
    if result["schema_error"]:
        return "schema_error"
    if result["unscored"]:
        return result["unscored"]
    return result["select"]


def constant_policies(rows):
    """对照基线：某条线上恒保持父产物、或恒试默认配置并在它与父产物之间取优时的命中率 / 收益。"""
    out = {}
    for key in sorted({row["dataset_key"] for row in rows}):
        members = [row for row in rows if row["dataset_key"] == key]
        default = option_key({**cs.DEFAULTS[key]})
        table = {PARENT: members[0]["parent_metric"], "default_trial": members[0]["outcomes"].get(default)}
        out[key] = {}
        for name, pick in table.items():
            values = [utility(row, row["parent_metric"] if name == PARENT else max(
                [row["parent_metric"], pick], key=lambda item: gain(row, item))) for row in members]
            out[key][name] = {"best_rate": round(sum(1 for value in values if value >= 1 - TOLERANCE) / len(members), 4),
                              "utility_mean": round(sum(values) / len(members), 5)}
    return out


# ----------------------------------------------------------------- 失败聚类

TRIAL_FIELDS = ("epochs", "learning_rate", "batch_size", "target_cap", "group_balanced", "class_weight_factor", "selection")


def _keep_kind(record, label, trials):
    """保留的是比父产物更差的候选/既有产物 = 误采纳；否则 = 该采用却回滚。"""
    if label != PARENT and gain(record, selection_value(record, label, trials)) < gain(record, record["parent_metric"]):
        return "false_adopt"
    return "false_rollback"


def plan_miss_kinds(record, tried):
    """取舍已是可选范围内最优，但方案里没有任何配置达到最优：按与最优档位差在哪些字段上归类。"""
    key = record["dataset_key"]
    best_tried = max(tried, key=lambda name: gain(record, tried[name]))
    tried_config = json.loads(best_tried)
    target = record["gold"]["value"]
    equivalents = [trial for trial in bsb.trial_options(key)
                   if abs(record["outcomes"][option_key(trial)] - target) <= TOLERANCE]
    nearest = min(equivalents, key=lambda trial: (sum(1 for name in TRIAL_FIELDS if trial.get(name) != tried_config.get(name)),
                                                  option_key(trial)))
    return [name + "_off" for name in TRIAL_FIELDS if nearest.get(name) != tried_config.get(name)]


def failure_kinds(record, result):
    if result["schema_error"]:
        return ["schema_error"]
    if result["unscored"] or is_best(result):
        return []
    plan, kept, gold = result["plan"], result["select"], record["gold"]["option"]
    if plan["action"] == "skip":
        # 有优于全部既有产物的试验可训，却整轮跳过
        return ["skip_miss"] if gold in record["outcomes"] else [_keep_kind(record, kept, [])]
    tried = {option_key(item["config"]): item["metric"] for item in result["trials"]}
    available = {**tried, PARENT: record["parent_metric"],
                 **{item["artifact_id"]: item["metric"] for item in record["earlier"]}}
    best_available = max(available, key=lambda name: gain(record, available[name]))
    if gain(record, result["value"]) < gain(record, available[best_available]) - TOLERANCE:
        # 训练后手里就有更好的选项，却保留了别的
        return [_keep_kind(record, kept, result["trials"])]
    if gold in record["outcomes"]:
        return plan_miss_kinds(record, tried)
    return []


def cluster(rows, results):
    groups = defaultdict(lambda: {"count": 0, "lost": 0.0, "records": []})
    for row in rows:
        result = results[row["id"]]
        if result["unscored"]:               # 扩宽试验没有反事实结局：不计分，也不算失败
            continue
        for kind in failure_kinds(row, result):
            entry = groups[(row["dataset_key"], kind)]
            entry["count"] += 1
            entry["lost"] += 1.0 - (result["utility"] or 0.0)
            entry["records"].append(row["id"])
    ranked = sorted(groups.items(), key=lambda item: (-item[1]["lost"], -item[1]["count"], item[0]))
    return [{"dataset_key": key[0], "kind": key[1], "count": value["count"], "lost": round(value["lost"], 5),
             "records": value["records"][:8]} for key, value in ranked]


# ----------------------------------------------------------------- 账本驱动的策略

def load_history():
    """知识账本里已试过的编辑：{(dataset_key, kind): [账本行…]}，时间序。"""
    history = defaultdict(list)
    for row in ep.read_jsonl(LEDGER):
        if row.get("action") == EVOLVE_ACTION:
            cluster_row = row.get("cluster") or {}
            history[(cluster_row.get("dataset_key"), cluster_row.get("kind"))].append(row)
    return history


def tried_rungs(history, key):
    return {(int(row.get("level") or 0), row.get("kind")) for row in history.get(key, [])}


def next_rung(history, key):
    return next((rung for rung in ep.LADDER if rung not in tried_rungs(history, key)), None)


# L0：末段追加判据
EDITS = {
    "skip_miss": (
        "方案判据：只要账本里最近几轮没有稳定收益、或父模型已训练轮数不多，就不要 skip；"
        "在预算内安排试验，由取舍阶段决定是否采用。"),
    "false_rollback": (
        "取舍判据：trials.metric 与 parent.local_public_metric 同源同值，直接比较；有候选优于父产物与既有产物时必须选它，"
        "不要在没有退化证据时选 parent。"),
    "false_adopt": (
        "退化判据：候选的 trials.metric 不优于父产物时选 parent；不要为了有产出而采用更差的候选或更差的既有产物。"),
    "epochs_off": (
        "续训轮数判据：公开验证片上的收益在父模型已训练轮数之上很快饱和，轮数偏大只会偏离已验证最优点；"
        "在 policy_space.trial_fields.epochs 内拉开小、中、大档位各试一条，不要只取最大值。"),
    "learning_rate_off": (
        "学习率判据：从父检查点续训时学习率决定单步改动幅度；父模型在公开验证片上已接近饱和时优先试较小的学习率。"),
    "batch_size_off": (
        "批大小判据：batch_size 只在 trial_fields 给出的档位内选择；没有明确依据时保持 defaults.batch_size。"),
    "target_cap_off": (
        "截顶判据：target_cap 把训练目标截到上限，公开验证片被长寿命样本主导时偏小的截顶值更稳；"
        "按 train_target/validation_target 的 max 与 mean 在不同试验里对比不同档位，不要默认取中间值。"),
    "group_balanced_off": (
        "分组均衡判据：验证片与训练片的分组构成不一致时，分组均衡往往更稳；同轮安排 group_balanced 取 true 与 false 的试验各一条再比较。"),
    "class_weight_factor_off": (
        "类别权重判据：class_weight_factor 只能原样取 policy_space 列出的 12 组（单个类加倍或减半）；默认不调，"
        "要试时每轮最多一条，且同轮留一条不调的对照。默认设置（lr=0.001、16 轮）下，均衡之上把乙醛放大到 6 倍，"
        "macro-F1 由 0.797 降到 0.697；同设置下乙醇减半或加倍都是 0.773，低于均衡的 0.797；其他学习率与轮数下两者"
        "互有胜负，要试就靠同轮对照。"
        "（依据：outputs/space_probe/class_weights.json#results.lr0.001-e16；适用：A 线；范围：lr=0.001、16 轮）"),
    "selection_off": (
        "取档方式判据：selection=best 回到轮内验证最优的 epoch，只在末轮明确更稳时才用 selection=last；没有依据时取 best。"),
    "schema_error": (
        "输出格式：方案阶段只回复 {\"action\":\"train\",\"trials\":[…]} 或 {\"action\":\"skip\",\"select\":…}，每条试验的字段恰好是"
        " defaults 列出的键（可选 hidden），取值必须在 trial_fields 内；取舍阶段只回复 {\"select\":<选项>}；不要加解释、单位或 Markdown 代码块。"),
}

# L1：把同一条依据改成"先做什么"的硬性程序，放在第一段之后
PROCEDURES = {
    "skip_miss": (
        "决策程序（先判断是否跳过）：先看 ledger_outcomes 与 parent.epochs；只有连续多轮采用后公开指标没有改善时才 skip，"
        "否则在预算内安排试验。"),
    "false_rollback": (
        "决策程序（先比较再取舍）：取舍阶段先在 trials.metric 与 parent.local_public_metric 之间找最大收益项，必须选它。"),
    "false_adopt": (
        "决策程序（先判断是否回滚）：若本轮所有候选的 metric 都不优于父模型与既有产物，输出 select=parent。"),
    "epochs_off": (
        "决策程序（先做再选轮数）：先看 parent.epochs 与 recent_history，再在 trial_fields.epochs 里按小、中、大三档各排一条试验。"),
    "learning_rate_off": (
        "决策程序（先做再选学习率）：父模型本地验证已饱和时优先排 trial_fields.learning_rate 里较小的档位；"
        "只有公开数据明显漂移时才排较大学习率。"),
    "batch_size_off": (
        "决策程序（先做再选批大小）：batch_size 直接取 defaults.batch_size；预算有余量时再排一条相邻档位对比。"),
    "target_cap_off": (
        "决策程序（先做再选截顶）：先比较 train_target.max 与 validation_target.max；再用不同试验对比 target_cap 的各档。"),
    "group_balanced_off": (
        "决策程序（先做再选分组均衡）：先看 validation_target 与 train_target 的分布差；分布差大时排 group_balanced=true 的试验。"),
    "class_weight_factor_off": (
        "决策程序（先定是否调类别权重）：默认不填 class_weight_factor；确有单类偏弱的证据时，只从列出的 12 组里取一组排一条试验，"
        "同轮保留一条不调的对照。"),
    "selection_off": (
        "决策程序（先定取档方式）：每条试验默认 selection=best；只有末轮更稳的依据明确时才把其中一条改成 last。"),
    "schema_error": (
        "决策程序（先定格式）：方案阶段先写 action，再写 trials，逐条按 defaults 的键从 trial_fields 取值；"
        "取舍阶段只写 select。"),
}

QUERIES = {
    "skip_miss": "early stopping validation best checkpoint",
    "false_rollback": "early stopping validation best checkpoint",
    "false_adopt": "catastrophic forgetting fine-tuning stability",
    "epochs_off": "early stopping validation overfitting epochs",
    "learning_rate_off": "fine tuning learning rate stability",
    "batch_size_off": "batch size generalization",
    "target_cap_off": "remaining useful life regression target distribution",
    "group_balanced_off": "class imbalance reweighting generalization",
    "class_weight_factor_off": "class balanced loss reweighting imbalanced classification long-tailed",
    "selection_off": "model selection validation checkpoint",
    "schema_error": "model drift",
}
CLAIM_MAP = {   # 检索没召回已登记来源时的兜底依据（同样可核验）
    "skip_miss": ["c-early-stopping"],
    "false_rollback": ["c-early-stopping"],
    "false_adopt": ["c-catastrophic-forgetting", "c-finetune-stability"],
    "epochs_off": ["c-early-stopping"],
    "learning_rate_off": ["c-learning-rate", "c-finetune-stability"],
    "batch_size_off": ["c-batch-generalization"],
    "target_cap_off": ["c-bearing-rul", "c-cmapss-rul"],
    "group_balanced_off": ["c-bearing-rul", "c-cmapss-rul"],
    "class_weight_factor_off": ["c-class-balanced-loss"],   # 语料：m-arxiv-class-balanced-loss / m-github-class-balanced-loss
    "selection_off": ["c-early-stopping"],
    "schema_error": [],
}


def evidence_for(kind, kb, root=None):
    """提交通道独有的失败类型在这里检索；其余沿用 decision 通道的检索词与兜底依据。"""
    if kind in ep.QUERIES:
        return ep.evidence_for(kind, kb, root=root)
    path = (Path(root) if root else PR_DIR) / "sources.json"
    claims = json.loads(path.read_text(encoding="utf-8")).get("claims", []) if path.exists() else []
    sources = {hit["source"] for hit in kb.search(QUERIES[kind], k=6, task="method", max_chars=1300)}
    picked = ([claim for claim in claims if claim.get("corpus_source") in sources]
              or [claim for claim in claims if claim.get("id") in CLAIM_MAP.get(kind, ())])
    return [{"source": claim["corpus_source"], "title": claim["claim"][:80], "claim": claim["id"]} for claim in picked]


def option_stats(rows):
    """从切片外 dev 挖统计：每条线上最优取舍的构成（保持父产物 / 选回既有产物 / 某条试验），以及最优试验各字段的取值分布。"""
    stats = {}
    for key in sorted({row["dataset_key"] for row in rows}):
        members = [row for row in rows if row["dataset_key"] == key]
        trials = [row["gold"]["trial"] for row in members if row["gold"].get("trial")]
        stats[key] = {"states": len(members),
                      "gold": dict(Counter("trial" if row["gold"].get("trial") else
                                           PARENT if row["gold"]["option"] == PARENT else "earlier" for row in members)),
                      "fields": {name: dict(Counter(str(trial[name]) for trial in trials if name in trial))
                                 for name in TRIAL_FIELDS}}
    return stats


def table_sentence(top, stats, line=None):
    """把统计写成一句可执行判据；切片外该线样本不足（< MIN_STATS_SUPPORT 个父状态）时返回 None，不拿一两个状态当规律。"""
    key, kind = top["dataset_key"], top["kind"]
    entry = (stats or {}).get(key)
    if not entry or entry["states"] < MIN_STATS_SUPPORT:
        return None
    scope = "（依据：benchmarks/submission/bench.jsonl#gold；适用：%s 线；范围：切片外 dev %d 个父状态）" % (
        line or key, entry["states"])
    total, gold = entry["states"], entry["gold"]
    label = "%s线 %d 个父状态" % (key, total)
    trained = gold.get("trial", 0) + gold.get("earlier", 0)
    if kind in ("false_adopt", "false_rollback"):
        if kind == "false_adopt":
            return ("实验账本（切片外 dev 反事实）：%s中 %d 个应保持父产物；候选公开指标不优于父产物时输出 select=parent。%s"
                    % (label, gold.get(PARENT, 0), scope)) if gold.get(PARENT) else None
        return ("实验账本（切片外 dev 反事实）：%s中 %d 个应采用更好的产物、仅 %d 个应保持父产物；"
                "没有明确退化依据时不要选 parent。%s"
                % (label, trained, gold.get(PARENT, 0), scope)) if trained else None
    if kind == "skip_miss":
        return ("实验账本（切片外 dev 反事实）：%s中 %d 个存在优于全部既有产物的试验；不要 skip，在预算内安排试验。%s"
                % (label, gold.get("trial", 0), scope)) if gold.get("trial") else None
    if kind == "schema_error":
        return None
    counter = Counter(entry["fields"].get(kind[:-len("_off")]) or {})
    if not counter:
        return None
    value, hits = counter.most_common(1)[0]
    return ("实验账本（切片外 dev 反事实）：%s的最优试验里 %s=%s 占 %d/%d；"
            "公开数据摘要相近时把它排进本轮试验。%s" % (label, kind[:-len("_off")], value, hits, sum(counter.values()), scope))


def propose_edit(text, top, level=0, stats=None, line=None):
    """按账本分级做一处编辑，返回 (新全文, 编辑说明, 级别) 或 (None, 原因, 级别)。长度增幅 ≤100%。"""
    kind = top["kind"]
    body = text.strip()
    separator = "\n\n" if "\n\n" in body else "\n"
    paragraphs = [p for p in body.split(separator) if p.strip()]
    if len(paragraphs) < 2:
        return None, "prompt has fewer than 2 paragraphs", level
    if level == 0:
        addition = EDITS[kind]
        if addition in paragraphs[-1]:
            return None, "edit already present", level
        paragraphs[-1] = paragraphs[-1].rstrip() + ("\n" if separator == "\n" else " ") + addition
        why = "L0 append_rule: %s" % kind
    elif level == 1:
        procedure = PROCEDURES[kind]
        if any(procedure in paragraph for paragraph in paragraphs):
            return None, "procedure already present", level
        paragraphs.insert(1, procedure)
        why = "L1 front_load_procedure: %s" % kind
    elif level == 2:
        sentence = table_sentence(top, stats, line=line)
        if not sentence:
            return None, "no ledger rules for %s" % kind, level
        if any(sentence in paragraph for paragraph in paragraphs):
            return None, "ledger rules already present", level
        paragraphs.insert(1, sentence)
        why = "L2 inject_decision_table: %s" % kind
    else:
        return None, "unknown edit level %d" % level, level
    candidate = separator.join(paragraphs) + "\n"
    if len(candidate) > len(text) * (1 + MAX_CHARS_GROWTH):
        return None, "edit grows prompt by more than %.0f%%" % (MAX_CHARS_GROWTH * 100), level
    return candidate, why, level


def _registered(candidate_text):
    return [name for name, entry in (pr.load_manifest(PR_DIR).get("versions") or {}).items()
            if entry.get("sha256") == ep.sha(candidate_text)]


def used_versions(root=None):
    path = (Path(root) if root else PR_DIR) / "sources.json"
    if not path.exists():
        return set()
    return {claim["used_in"] for claim in json.loads(path.read_text(encoding="utf-8")).get("claims", [])
            if claim.get("used_in")}


# ----------------------------------------------------------------- LLM 评估

class Evaluator:
    """OpenAI 兼容 / PyTRIO 提交决策回放；结果按 (提示词 sha, 记录 id, 记录内容 sha) 落盘缓存。"""

    def __init__(self, offline=False):
        self.offline = offline
        self.client = None
        self.ledger = None
        self.cache = {}
        for row in ep.read_jsonl(CACHE):
            if row.get("plan_tokens") is None:
                continue                      # 没把方案阶段分开记的旧缓存：作废，重新评估
            self.cache[(row["prompt_sha256"], row["record_id"], row.get("record_sha256"))] = row
        if offline:
            return
        try:
            from harness.budget import BudgetLedger
            from harness.config import BudgetConfig, LLMConfig
            from harness.llm import LLMClient
        except Exception as exc:
            print("[warn] 无法导入 harness.llm：%s（转 offline）" % exc, flush=True)
            self.offline = True
            return
        self.ledger = BudgetLedger(BudgetConfig(), BUDGET)
        self.client = LLMClient(LLMConfig(mode="pytrio", temperature=0.0), self.ledger)
        if not self.client.available:
            print("[warn] LLM 不可用（pytrio 未安装或 mode=off）", flush=True)
            self.client = None

    def decide(self, prompt_text, record):
        rev = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        key = (ep.sha(prompt_text), record["id"], rev)
        if key in self.cache:
            return dict(self.cache[key], cached=True)
        if self.client is None or self.offline:
            raise RuntimeError("offline: no LLM evaluator")
        before = self.client.stats()["tokens"]
        marks = {}

        def ask(system, messages, max_tokens):
            return self.client.chat(system, messages[-1]["content"], max_tokens=max_tokens)

        def mark(phase):
            marks[phase] = self.client.stats()["tokens"] - before

        result = play(ask, prompt_text, record, mark=mark)
        result["tokens"] = self.client.stats()["tokens"] - before
        result["plan_tokens"] = marks["plan"] if "plan" in marks else result["tokens"]   # 方案都没过：全部算方案阶段
        if result["schema_error"].endswith("llm_unavailable"):
            result["schema_error"] += ": " + (self.client.last_error or "")
        ep.append_jsonl(CACHE, {"prompt_sha256": key[0], "record_id": record["id"], "record_sha256": rev, **result})
        self.cache[key] = result
        return result


# ----------------------------------------------------------------- 触发与质检

def fingerprints():
    """只取"内容"：本线提交账本的逐轮结局、检索库摘要、本线基准记录、本线 active 版本；进化自己写的账本行不计入。

    提交账本与基准都只算本线的行：别的线新跑一轮或重建基准，不会让这条线重跑。
    """
    def digest(value):
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
        return "sha256:" + hashlib.sha256(raw).hexdigest()[:16]

    knowledge = sorted(
        (str(row.get("action")), str(row.get("source")), str(row.get("sha256")), str(row.get("card")))
        for row in ep.read_jsonl(LEDGER) if row.get("action") in ("crawl", "extract"))
    outcomes = [{field: row.get(field) for field in ("dataset_key", "round_index", "model_call_id", "prompt_sha256",
                                                      "action", "agent_select", "candidate_metric", "platform_delta")}
                for row in ep.read_jsonl(SUBMISSION_LEDGER)
                if row.get("stage") == cs.LEDGER_STAGE and row.get("dataset_key") == LINE]
    return {"bench_sha256": digest(load_bench()),
            "knowledge_digest": KnowledgeBase.load(KB_DIR).digest(),
            "knowledge_ledger": digest(knowledge), "submission_ledger": digest(outcomes),
            "active": pr.load_manifest(PR_DIR).get("active")}


def verify_and_guard(start_version):
    """闭环末端的专业性质检；本轮若有采纳而引证不成立，active 自动回滚到本轮起点并解绑 claim。"""
    result = vs.verify(claims_path=PR_DIR / "sources.json", report_path=REPORTS / report_name("sources_submission"),
                       registry=PR_DIR / "manifest.json")
    ok = result["failed"] == 0
    active = pr.load_manifest(PR_DIR)["active"]
    rolled = False
    if not ok and active != start_version:
        pr.activate(start_version, root=PR_DIR, credential=pr.make_credential(
            start_version, "rollback", "source_verify",
            "引证质检不成立，回滚到本轮起点", reason="; ".join(result["problems"][:3]) or "source verification failed",
            verification=pr.rollback_verification(start_version, root=PR_DIR)))
        pr.record_metrics(active, {"rolled_back": {"at": ep.now(), "reason": "source verification failed"}},
                          root=PR_DIR)
        ep.release_claims(active, root=PR_DIR)
        rolled = True
        ep.append_jsonl(LEDGER, {"ts": ep.now(), "action": "submission_prompt_rollback", "line": LINE,
                                 "from": active, "to": start_version, "reason": "source verification failed",
                                 "problems": result["problems"]})
    ep.append_jsonl(LEDGER, {"ts": ep.now(), "action": "submission_source_verify", "line": LINE,
                             "status": "ok" if ok else "failed", "problems": result["problems"],
                             "active": start_version if rolled else active})
    return {"ok": ok, "problems": result["problems"], "rolled_back": rolled,
            "claims": result["claims"], "passed": result["passed"]}


def recheck_pending(version, current_score, manifest, slice_ids):
    """检查点复验：active 版本登记的验证条件在这里兑现；不成立自动退回 parent 并记录失效原因。"""
    entry = (manifest.get("versions") or {}).get(version) or {}
    verification = (entry.get("metrics") or {}).get("verification")
    if not isinstance(verification, dict) or verification.get("status") != "pending":
        return None
    outcome = pg.evaluate_verification(verification, current_score) \
        if (verification.get("baseline") or {}).get("best_rate") is not None else None
    if outcome is None:
        # 无机读基线的复验条件（人工/回退登记）：条件仍挂账，等带读数的下一次登记再机读兑现
        return None
    if outcome["ok"]:
        pr.record_metrics(version, {"verification": {**verification, "status": "passed",
                                                     "checked_at": ep.now(), "result": outcome}}, root=PR_DIR)
        return {"ok": True, "rolled_back": False, "result": outcome}
    parent = verification.get("parent")
    pr.record_metrics(version, {"verification": {**verification, "status": "failed",
                                                 "checked_at": ep.now(), "result": outcome}},
                      root=PR_DIR)
    rolled = parent in (manifest.get("versions") or {})
    if rolled:
        pr.activate(parent, root=PR_DIR, credential=pr.make_credential(
            parent, "rollback", "checkpoint_recheck", "检查点复验条件不成立，退回 parent",
            reason=json.dumps(outcome, ensure_ascii=False),
            verification=pr.rollback_verification(parent, root=PR_DIR)))
    ep.append_jsonl(LEDGER, {"ts": ep.now(), "action": "submission_prompt_verification_failed",
                             "channel": CHANNEL, "line": LINE, "from": version, "to": parent,
                             "condition": verification.get("condition"), "result": outcome})
    return {"ok": False, "rolled_back": rolled, "to": parent, "result": outcome}


# ----------------------------------------------------------------- 主流程

def score_versions(versions, eval_size, line=None):
    """只评估、不进化：把已登记的版本各自在 dev 切片上回放打分并写报告。

    不做编辑、不登记新版本、不改 active、不写触发指纹、不碰注册表；给手工登记、绕过门禁的版本
    一个可比较的读数（分数低只说明在这批父状态上取舍欠佳，不等于内容错，怎么改由人决定）。
    """
    use_line(line)
    rows = load_bench()
    # split 缺省视为 dev：仓库发布版 bench 已脱敏（只含 dev 记录、不带 split 标注）
    dev = sorted((row for row in load_bench() if row.get("split", "dev") == "dev"),
                 key=lambda row: (hashlib.sha256(row["id"].encode()).hexdigest(), row["id"]))
    slice_rows = dev[:eval_size or None]
    evaluator = Evaluator()
    if evaluator.client is None:
        raise SystemExit("没有可用的 LLM 评估器（pytrio 未安装、无 key 或 offline）")
    REPORTS.mkdir(parents=True, exist_ok=True)
    registry = pr.load_manifest(PR_DIR)
    report = {"created_at": ep.now(), "channel": CHANNEL, "line": line, "mode": "score_only",
              "active": registry["active"],
              "bench_sha256": ep.sha(BENCH.read_text(encoding="utf-8")),
              "bench": {"dev": len(dev), "slice_ids": [row["id"] for row in slice_rows]}, "scores": {}}
    for version in versions:
        if version not in registry["versions"]:
            raise SystemExit("版本未登记：%s（已登记 %s）" % (version, sorted(registry["versions"])))
        prompt = pr.load(version, PR_DIR)
        results = {row["id"]: evaluator.decide(pg.compose(prompt["text"], registry), row) for row in slice_rows}
        per_line = {key: score({row["id"]: results[row["id"]] for row in slice_rows if row["dataset_key"] == key},
                               [row for row in slice_rows if row["dataset_key"] == key])
                    for key in sorted({row["dataset_key"] for row in slice_rows})}
        report["scores"][version] = {
            "sha256": prompt["sha256"], "chars": len(prompt["text"]), "slice": score(results, slice_rows),
            "per_line": per_line, "failures": cluster(slice_rows, results),
            "records": [{"id": row["id"], "round_index": row["round_index"],
                         "plan": {name: results[row["id"]]["plan"][name] for name in ("action",)} if results[row["id"]]["plan"] else None,
                         "trials": [item["config"] for item in results[row["id"]]["trials"]],
                         "select": results[row["id"]]["select"], "value": results[row["id"]]["value"],
                         "gold": row["gold"]["value"], "utility": results[row["id"]]["utility"],
                         "schema_error": results[row["id"]]["schema_error"], "unscored": results[row["id"]]["unscored"]}
                        for row in slice_rows]}
        print("[score] %s %s %s" % (line, version, json.dumps(report["scores"][version]["slice"], ensure_ascii=False)), flush=True)
    report["active_after"] = pr.load_manifest(PR_DIR)["active"]
    path = REPORTS / report_name("submission_score-" + ep.now().replace(":", "").replace("+", "_"))
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": "scored", "channel": CHANNEL, "line": line, "active": report["active"],
            "active_unchanged": report["active"] == report["active_after"], "report": str(path),
            "scores": {version: {"slice": item["slice"], "best_rate_by_line": {
                key: value["best_rate"] for key, value in item["per_line"].items()}}
                       for version, item in report["scores"].items()}}


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--score-versions", default=None,
                        help="只评估不进化：逗号分隔的已登记版本，各自在 dev 切片上打分并写报告，不改 active、不消费触发")
    parser.add_argument("--line", choices=LINES, default=None,
                        help="只处理这一条线的提示词（prompts/submission/<line>/）；缺省 A/B/C 依次各跑一遍，互不影响")
    parser.add_argument("--eval-size", type=int, default=DEFAULT_EVAL_SIZE,
                        help="每条线的 dev 评估切片条数（0 = 全部 dev；L2 统计只从切片外的 dev 挖，所以缺省留一部分在外）")
    parser.add_argument("--max-generations", type=int, default=2)
    parser.add_argument("--offline", action="store_true", help="不调 LLM，只做质检")
    parser.add_argument("--freeze", action="store_true", help="冻结自动晋升：只登记候选与分数，不改 active")
    parser.add_argument("--unfreeze", action="store_true", help="解除冻结（需确认有人工复核）")
    parser.add_argument("--force", action="store_true", help="忽略触发指纹，强制重跑")
    parser.add_argument("--root", default=None, help="工作区根目录（缺省为本仓库）")
    parser.add_argument("--channel", choices=("submission",), default="submission", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.root:
        use_root(args.root)
        vs.use_root(args.root)
    if args.freeze or args.unfreeze:
        # 显式记账路径：冻结/解冻都写知识账本（含文件 sha），文件缺失或与账本失配会被 freeze_state 拒绝。
        if args.freeze:
            pr.freeze(by="operator", reason="规则落地/实验验证期间冻结自动晋升", root=ROOT)
        else:
            pr.unfreeze(by="operator", reason="人工复核后解除冻结", root=ROOT)
        return ep._emit({"status": "frozen" if args.freeze else "unfrozen", "channel": CHANNEL,
                         "freeze": freeze_active()})
    lines = [args.line] if args.line else list(LINES)

    if args.score_versions:
        versions = [name.strip() for name in args.score_versions.split(",") if name.strip()]
        summaries = [score_versions(versions, args.eval_size, line) for line in lines]
    else:
        summaries = [evolve_line(args, line) for line in lines]
    if args.line:
        return ep._emit(summaries[0])
    statuses = sorted({item["status"] for item in summaries})
    return ep._emit({"status": ",".join(statuses), "channel": CHANNEL,
                     "active": {item["line"]: item["active"] for item in summaries},
                     "lines": {item["line"]: item for item in summaries}})


def evolve_line(args, line):
    """一条线的一轮进化：触发 → 回放 → 聚类 → 编辑 → 门禁 → 质检，只读写这条线的注册表与报告。"""
    use_line(line)
    REPORTS.mkdir(parents=True, exist_ok=True)
    # 规则锁先于一切：规则 sha 与锁不一致又没确认，就不消费触发、不评估、不编辑
    rules = pg.lock_rules(ROOT, confirm=False)
    if not rules["ok"]:
        active = pr.load_manifest(PR_DIR)["active"]
        (REPORTS / report_name("submission_latest")).write_text(json.dumps({
            "created_at": ep.now(), "channel": CHANNEL, "line": line, "active": active,
            "prompt_track": {"status": "blocked", "reason": "gate_rules_changed", "problem": rules["problem"],
                             "held": rules["held"].get("sha256"), "current": rules["rules"]["sha256"]}},
            ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"status": "blocked", "channel": CHANNEL, "line": line, "reason": "gate_rules_changed",
                "problem": rules["problem"], "active": active}
    current_fp = fingerprints()
    due, changed = ep.trigger_due(current_fp, args.force, TRIGGER)
    if not due:
        return {"status": "skipped", "channel": CHANNEL, "line": line,
                "reason": "nothing changed since last evolution",
                "active": current_fp["active"], "fingerprints": current_fp}
    print("[trigger] %s due: %s | active=%s" % (line, ", ".join(changed), current_fp["active"]), flush=True)

    rows = load_bench()
    # split 缺省视为 dev：仓库发布版 bench 已脱敏（只含 dev 记录、不带 split 标注）
    dev = [row for row in rows if row.get("split", "dev") == "dev"]
    test = [row for row in rows if row.get("split") == "test"]
    if not dev:
        raise SystemExit("提交基准没有 dev 记录")
    slice_rows = sorted(dev, key=lambda row: (hashlib.sha256(row["id"].encode()).hexdigest(), row["id"]))[
        :args.eval_size or None]
    slice_ids = {row["id"] for row in slice_rows}
    print("[bench] %s total=%d dev=%d test=%d(sealed) slice=%d"
          % (line, len(rows), len(dev), len(test), len(slice_rows)), flush=True)

    evaluator = Evaluator(offline=args.offline)
    kb = KnowledgeBase.load(KB_DIR)
    history = load_history()
    # 统计只从"切片外的 dev"里挖，避免把评分集的规律写进提示词
    mined = option_stats([row for row in dev if row["id"] not in slice_ids])
    start = pr.load(root=PR_DIR)
    manifest = pr.load_manifest(PR_DIR)
    # 反例留档：先读本线所有版本记下的 counter_evidence，下一轮不许复述已被否证的断言
    refuted = [item for entry in (manifest.get("versions") or {}).values()
               for item in ((entry.get("metrics") or {}).get("counter_evidence") or [])
               if isinstance(item, dict) and item.get("topic")]

    def next_rung_label(key):
        rung = next_rung(history, key)
        return "L%d %s" % rung if rung else "exhausted"

    report = {"created_at": ep.now(), "channel": CHANNEL, "line": line,
              "trigger": {"changed": changed, "fingerprints": current_fp},
              "bench": {"rows": len(rows), "dev": len(dev), "test": len(test), "slice_ids": [r["id"] for r in slice_rows]},
              "active": start["version"], "generations": [],
              "freeze": freeze_active(),
              "gate": {"format": pg.GATE_FORMAT, "rules": rules["rules"], "rules_ok": rules["ok"],
                       "min_flips": MIN_FLIPS, "min_cluster_rows": MIN_CLUSTER_ROWS,
                       "max_token_ratio": MAX_TOKEN_RATIO,
                       "kernel_sha256": (manifest.get("kernel") or {}).get("sha256")},
              "strategy": {"ledger_history": {"%s/%s" % key: len(attempts) for key, attempts in history.items()},
                           "next_rung": {"%s/%s" % key: next_rung_label(key)
                                         for key in {(line, kind) for kind in EDITS}},
                           "counter_evidence": refuted,
                           "option_stats(out_of_slice_dev)": mined},
              "rule_track": None}
    print("[strategy] history=%s" % report["strategy"]["ledger_history"], flush=True)

    guard = ep.budget_guard(evaluator, len(slice_rows), 3 * max(1, args.max_generations)) if evaluator.ledger else None
    if evaluator.client is None:
        report["prompt_track"] = {"status": "blocked",
                                  "reason": "offline" if args.offline else "no LLM evaluator (pytrio unavailable)"}
    elif guard is not None and not guard["ok"]:
        report["prompt_track"] = {"status": "blocked", "reason": "budget guard", "guard": guard}
    if "prompt_track" in report:
        # 未真正评估：不消费触发，等下次有模型/有预算再跑
        report["source_verify"] = verify_and_guard(start["version"])
        (REPORTS / report_name("submission_latest")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        summary = {"status": "offline" if args.offline else "blocked", "channel": CHANNEL, "line": line,
                   "reason": report["prompt_track"]["reason"], "source_verify": report["source_verify"],
                   "active": start["version"]}
        if "guard" in report["prompt_track"]:
            summary["guard"] = report["prompt_track"]["guard"]
        return summary

    current = start
    current_results = {row["id"]: evaluator.decide(pg.compose(current["text"], manifest), row) for row in slice_rows}
    current_score = score(current_results, slice_rows)
    if current_score["schema_errors"] == len(slice_rows):
        report["prompt_track"] = {"status": "blocked", "reason": "LLM 全部调用失败：%s" % (
            next(iter(current_results.values()))["schema_error"])}
        (REPORTS / report_name("submission_latest")).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return {"status": "blocked", "channel": CHANNEL, "line": line,
                "reason": report["prompt_track"]["reason"], "active": start["version"]}
    # active 版本的基线指标回填注册表（只补 metrics，不动正文）
    entry = pr.load_manifest(PR_DIR)["versions"].get(current["version"]) or {}
    if not (entry.get("metrics") or {}).get("submission_bench"):
        pr.record_metrics(current["version"], {"submission_bench": dict(current_score, evaluated_at=ep.now())},
                          root=PR_DIR)
    print("[eval] %s %s %s" % (line, current["version"], json.dumps(current_score, ensure_ascii=False)), flush=True)

    # 检查点复验：上一个采纳版本登记的验证条件在这里兑现
    checkpoint = recheck_pending(current["version"], current_score, manifest, [row["id"] for row in slice_rows])
    if checkpoint is not None:
        report["checkpoint"] = checkpoint
        print("[recheck] %s %s" % (current["version"], json.dumps(checkpoint, ensure_ascii=False)), flush=True)
        if checkpoint.get("rolled_back"):
            manifest = pr.load_manifest(PR_DIR)
            current = pr.load(root=PR_DIR)
            current_results = {row["id"]: evaluator.decide(pg.compose(current["text"], manifest), row)
                               for row in slice_rows}
            current_score = score(current_results, slice_rows)
    baseline_version = current["version"]

    for generation in range(1, args.max_generations + 1):
        clusters = cluster(slice_rows, current_results)
        if not clusters:
            print("[gen %d] no failures left on slice" % generation, flush=True)
            break
        candidates_tried, adopted = [], None
        for top in clusters[:3]:
            key = (top["dataset_key"], top["kind"])
            candidate_text = why = kind = None
            level = 0
            rung = next_rung(history, key)
            # 同类失败从账本记到的下一档开始试；与已登记版本同文（或挖不出统计）则再升一档
            while rung is not None:
                level, kind = rung
                candidate_text, why, level = propose_edit(current["text"], top, level, mined, line=line)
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
            evidence = evidence_for(top["kind"], kb, root=PR_DIR)
            if not evidence and CLAIM_MAP.get(top["kind"]):
                # 依据没登记就不硬绑：changelog 如实写 none，这里提醒把 claim 补进本线的 prompts/submission/<line>/sources.json
                print("[warn] %s 的依据未登记：sources.json 里缺少 %s" % (top["kind"], ",".join(CLAIM_MAP[top["kind"]])),
                      flush=True)
            claim_ids = [item["claim"] for item in evidence]
            name = ep.next_version_name(current["version"], root=PR_DIR)
            static = pg.check_candidate(current["text"], candidate_text, manifest, root=ROOT, line=line,
                                        cs=cs, refuted=refuted)
            results = {row["id"]: evaluator.decide(pg.compose(candidate_text, manifest), row) for row in slice_rows}
            candidate_score = score(results, slice_rows)
            gain_rate = candidate_score["best_rate"] - current_score["best_rate"]
            gain_util = (candidate_score["utility_mean"] or 0) - (current_score["utility_mean"] or 0)
            token_ratio = token_growth(candidate_score, current_score)
            flips = sum(1 for row in slice_rows
                        if is_best(results[row["id"]]) and not is_best(current_results[row["id"]]))
            support = top["count"]
            frozen = freeze_active()
            # 一个指标明显改善，另一个指标不得变差；样本够（≥3 条翻转、≥2 条聚类）且静态门禁全过才晋升
            passes = ((gain_rate >= MIN_BEST_RATE_GAIN and gain_util >= -TOLERANCE)
                      or (gain_util >= MIN_UTILITY_GAIN and gain_rate >= -TOLERANCE)) \
                and candidate_score["schema_errors"] <= current_score["schema_errors"] \
                and candidate_score["unscored"] <= current_score["unscored"] \
                and token_ratio <= MAX_TOKEN_RATIO \
                and flips >= MIN_FLIPS and support >= MIN_CLUSTER_ROWS and static["ok"]
            improved = gain_rate > TOLERANCE or gain_util > TOLERANCE
            would_pass = passes
            passes = passes and not frozen
            status = "adopted" if passes else ("lead" if improved else "rejected")
            metrics = {"parent": current["version"], "candidate": name, "dev_slice": candidate_score,
                       "parent_slice": current_score, "gain_best_rate": round(gain_rate, 4),
                       "gain_utility": round(gain_util, 5), "token_ratio": round(token_ratio, 3),
                       "gate": {"min_best_rate_gain": MIN_BEST_RATE_GAIN, "min_utility_gain": MIN_UTILITY_GAIN,
                                "no_regression": True, "max_token_ratio": MAX_TOKEN_RATIO,
                                "min_flips": MIN_FLIPS, "flips": flips,
                                "min_cluster_rows": MIN_CLUSTER_ROWS, "cluster_rows": support,
                                "static_ok": static["ok"], "violations": [item["rule"] for item in static["violations"]],
                                "rules_sha256": static["rules"]["sha256"], "frozen": frozen,
                                "would_pass": would_pass, "passed": passes},
                       "cluster": top, "edit": why, "level": level, "claims": claim_ids,
                       "evidence": [item["source"] for item in evidence],
                       "counter_evidence": static["counter_evidence"], "gold_support": static["gold_support"],
                       "status": status}
            if passes:
                metrics["verification"] = pg.verification_record(metrics, [row["id"] for row in slice_rows])
            pr.register(name, candidate_text, parent=current["version"],
                        changelog="失败聚类 %s/%s（%d 条，损失 %.4f）：%s；依据 %s；翻转 %d 条（门槛 %d）；%s%s"
                                  % (top["dataset_key"], top["kind"], top["count"], top["lost"], why,
                                     ",".join(claim_ids) or "none", flips, MIN_FLIPS,
                                     {"adopted": "采纳", "lead": "候选池线索（样本不足或冻结中，不改 active）",
                                      "rejected": "拒绝"}[status],
                                     "" if static["ok"] else "；静态门禁拒绝：" + ",".join(
                                         item["rule"] for item in static["violations"])),
                        metrics=metrics, activate=passes, root=PR_DIR)
            if passes:
                ep.set_claims_used(name, claim_ids, root=PR_DIR)
            history[key].append({"status": status, "candidate": name, "level": level, "kind": kind})
            ep.append_jsonl(LEDGER, {"ts": ep.now(), "action": EVOLVE_ACTION, "channel": CHANNEL, "line": line,
                                     "status": status,
                                     "parent": current["version"], "candidate": name, "level": level, "kind": kind,
                                     "gain_best_rate": round(gain_rate, 4), "gain_utility": round(gain_util, 5),
                                     "token_ratio": round(token_ratio, 3), "flips": flips, "support": support,
                                     "violations": [item["rule"] for item in static["violations"]],
                                     "cluster": {k: top[k] for k in ("dataset_key", "kind", "count", "lost")},
                                     "claims": claim_ids, "evidence": [item["source"] for item in evidence]})
            candidates_tried.append(metrics)
            print("[gen %d] %s %s <- %s L%d best_rate=%s util=%s drate=%+.4f dutil=%+.5f tokens=%.2fx flips=%d -> %s"
                  % (generation, line, name, current["version"], level, candidate_score["best_rate"],
                     candidate_score["utility_mean"], gain_rate, gain_util, token_ratio, flips,
                     "ADOPTED" if passes else status), flush=True)
            if passes:
                adopted = {"version": name, "text": candidate_text, "score": candidate_score, **metrics}
                break
        report["generations"].append({"generation": generation, "parent": current["version"],
                                      "clusters": clusters[:5], "tried": candidates_tried,
                                      "adopted": adopted["version"] if adopted else None})
        if not adopted:
            break
        current = {"version": adopted["version"], "text": adopted["text"], "sha256": ep.sha(adopted["text"])}
        manifest = pr.load_manifest(PR_DIR)
        current_results = {row["id"]: evaluator.decide(pg.compose(current["text"], manifest), row)
                           for row in slice_rows}
        current_score = adopted["score"]

    remaining = cluster(slice_rows, current_results)
    # 到顶：切片上仍有失败，且每类失败的 L0/L1/L2 都已被拒 → 提示词轨无路可走
    report["exhausted"] = bool(remaining) and all(
        next_rung(history, (item["dataset_key"], item["kind"])) is None for item in remaining)
    report["final"] = {"active": pr.load_manifest(PR_DIR)["active"], "score": current_score,
                       "test_sealed": len(test), "constant_policies": constant_policies(slice_rows)}
    report["source_verify"] = verify_and_guard(baseline_version)
    # 指纹必须收尾时重新采集：本轮采纳会改 active，开跑时的指纹已过期。
    ep.save_trigger(fingerprints(), "ran" if not remaining or report["exhausted"] else "pending",
                    report["final"]["active"], TRIGGER)
    (REPORTS / report_name("submission_latest")).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                    encoding="utf-8")
    (REPORTS / report_name("submission_gen-%02d" % len(report["generations"]))).write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": "ran", "channel": CHANNEL, "line": line, "active": report["final"]["active"],
            "start": start["version"],
            "adopted": [g["adopted"] for g in report["generations"] if g.get("adopted")],
            "score": current_score, "exhausted": report["exhausted"],
            "source_verify": report["source_verify"]}


if __name__ == "__main__":
    raise SystemExit(run())
