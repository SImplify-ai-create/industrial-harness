# -*- coding: utf-8 -*-
"""提交决策的反事实基准（plan/select 两段式）：对本地十轮链上的每个父检查点，把白名单内每种试验配置
（学习率 × 批大小 × 截顶 × 分组均衡）从父检查点各续训一次到最大轮数，记下逐 epoch 的公开验证主指标曲线。
供 tools/evolve_prompts.py --channel submission 回放提示词用。

为什么记曲线而不是逐个档位各跑一次：续训是逐 epoch 的确定性循环，同一种配置跑 E 个 epoch 的轨迹就是
跑到最大轮数那条轨迹的前 E 步；selection=best 取前 E 个 epoch 里验证最优的那个，selection=last 取第 E 个。
所以一条曲线就能折算出该配置下全部 (epochs, selection) 档位的结局，与 _run_trial 直接跑出来的值同值
（构建时每种配置抽两条直接跑一遍核对，--no-check 可关）。

每个父状态一条记录：
  context   与 contest_submission._plan_request / _select_request 同一份上下文（平台父标量、公开数据摘要、
            账本、历史、离线检索片段、既有产物）；
  curves    每种配置的逐 epoch 公开验证主指标；
  parent_metric / earlier  父产物与既有产物的公开标量；
  gold      预算内可达的最优取舍（训练后取最优，所以只取决于最好的那条配置，与保持父产物/选回既有产物相比）。
hidden（扩宽）试验不在基准内：每个宽度都要重跑全部配置，代价过高；回放里遇到扩宽试验的记录记为"无法评分"。

dev/test 按父状态切分，同一条线的状态按 id 哈希确定性抽取 20% 进 test，test 全程封存；
第二条链及以后的链用 --chain 指定，id 加链号（sub-C2-r01）、各链独立抽 test。同一父检查点的曲线只算一次，
其余出现该检查点的父状态（起点包、连续 skip 的轮次）直接复用。
只用公开 train/validation 与本地已有产物，不碰隐藏代理集。

用法：
  py tools\\build_submission_bench.py --line A                      # A 线 10 个父状态
  py tools\\build_submission_bench.py --line B --rounds 1,2,3 --tag _s1 --no-finalize   # 分片并行，结果按行追加
  py tools\\build_submission_bench.py --line C --chain 2 --run outputs/chain2_10   # 第二条链：id 为 sub-C2-r01，独立抽 test
  py tools\\build_submission_bench.py --line B --rounds 0            # 只合并 finalize（跳过全部已存在的记录）
"""
import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import contest_submission as cs  # noqa: E402
from baselines.model import Model  # noqa: E402
from baselines.train import metrics, train_run  # noqa: E402

PKG = Path(os.environ.get("CONTEST_PKG_ROOT", r"D:\信我全队\20261125-harnessv2\20261125-qwen训练"))
CONFIG = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1", "C": "cpu-c-guide-20261110-v1"}
OUT_DIR = ROOT / "benchmarks" / "submission"
DEFAULT_RUN = "outputs/raw_agent_10_%s"
TOTAL_ROUNDS = 10
TEST_SHARE = 0.2
CHECK_TRIALS = 2   # 每种配置直接跑几条档位来核对曲线折算（best@最大轮数、last@中间轮数）


def option_key(value):
    return json.dumps(value, sort_keys=True)


def direction_of(key):
    return "higher" if key == "A" else "lower"


def curve_fields(key):
    return [name for name in sorted(cs.ALLOWED[key]) if name != "epochs"]


def curve_configs(key):
    """每条曲线对应一种"除轮数与取档方式以外全部相同"的试验配置。

    A 线的 class_weight_factor 是 12 组白名单（单类加倍或减半）：每组各跑一遍；
    全 1 等同固定配方（_extras 按没填处理），映射到不带系数的那条曲线，不单独跑。
    """
    names = curve_fields(key)
    base = [dict(zip(names, values)) for values in itertools.product(*(cs.ALLOWED[key][name] for name in names))]
    if key != "A":
        return base
    return base + [{**config, "class_weight_factor": list(option)}
                   for config in base for option in cs.CLASS_WEIGHT_FACTOR]


def curve_key(trial):
    return option_key({name: value for name, value in trial.items() if name not in ("epochs", "selection")})


def trial_options(key):
    """预算内可提交的全部单条试验配置（不含 hidden）。"""
    return [{**config, "epochs": epochs, "selection": selection}
            for epochs in cs.ALLOWED[key]["epochs"] for selection in cs.SELECTION for config in curve_configs(key)]


def outcome(curve, epochs, selection, direction):
    """按生产口径折算：last 取第 epochs 个 epoch；best 取前 epochs 个 epoch 里验证最优的（并列取最早）。"""
    values = curve["values"][:epochs]
    if selection == "last":
        return values[-1]
    return max(values) if direction == "higher" else min(values)


def outcomes_from(curves, key):
    direction = direction_of(key)
    return {option_key(trial): outcome(curves[curve_key(trial)], trial["epochs"], trial["selection"], direction)
            for trial in trial_options(key)}


def record_id(key, round_index, chain=1):
    """第一条链 sub-C-r01；第二条及以后的链 sub-C2-r01（不同链同一轮的父状态不同，id 不能撞）。"""
    return "sub-%s-r%02d" % (key, round_index) if chain == 1 else "sub-%s%d-r%02d" % (key, chain, round_index)


def curve_cache_key(key, state, platform_parent, parent_shape):
    """曲线只取决于父检查点本身：同一个父检查点（同 id、同公开标量、同形状）在多个父状态里出现时
    （起点包、连续 skip 的轮次、另一条链的同一轮），各配置的续训曲线直接复用，不再重跑。"""
    return (key, state["parent_id"], repr(float(platform_parent)),
            json.dumps(parent_shape, sort_keys=True))


def optional_space():
    """ALLOWED 之外的可选字段：A 线的 class_weight_factor 白名单、扩宽档位（hidden_options 的默认宽度）。
    扩宽试验不在基准内，但它属于决策空间，一变旧基准同样作废。"""
    import inspect
    from baselines.widen import hidden_options

    return {"class_weight_factor": [list(option) for option in cs.CLASS_WEIGHT_FACTOR],
            "hidden": list(inspect.signature(hidden_options).parameters["widths"].default)}


def space_digest():
    """提交决策空间（白名单 + 默认值 + 取档方式 + 轮内预算 + 可选字段）的指纹；每条基准记录都盖上它，空间一变旧基准即作废。"""
    raw = json.dumps([cs.ALLOWED, cs.DEFAULTS, cs.SELECTION, cs.BUDGET, optional_space()],
                     sort_keys=True, default=list).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def test_rounds(key, total=TOTAL_ROUNDS, chain=1):
    """某条线（某条链）进 test 的轮次：按 id 哈希确定性抽取，分片构建时结果不变；各链独立抽取。"""
    ordered = sorted(range(1, total + 1),
                     key=lambda r: hashlib.sha256(record_id(key, r, chain).encode()).hexdigest())
    return set(ordered[:max(1, math.ceil(total * TEST_SHARE))])


def load_curve_cache(out_dir, key):
    """从这条线已有的记录里读出可复用的曲线（旧版决策空间下构建的记录不读）。"""
    digest, cache = space_digest(), {}
    for path in sorted(Path(out_dir).glob("records_%s*.jsonl" % key)):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("space_sha256") == digest and row.get("curves"):
                context = row["context"]
                cache[curve_cache_key(key, {"parent_id": context["parent_id"]}, context["platform_parent_metric"],
                                       row["parent_shape"])] = (row["curves"], row["check"])
    return cache


def _shim(key, train, validation, parent):
    metric = cs.EXPECTED_METRICS[key]
    return SimpleNamespace(
        dataset_key=key, task={"task": cs._profile(key)["task"], "metric": metric, "metric_direction": direction_of(key)},
        data=SimpleNamespace(train_path=str(train), validation_path=str(validation)),
        parent=SimpleNamespace(descriptor={"checkpoint_paths": ["checkpoint.npz"]}, checkpoint_paths=["checkpoint.npz"],
                               path=lambda name, root=parent: Path(root) / name))


def _receipts(run_dir, line, total):
    rows = {}
    for r in range(1, total + 1):
        path = Path(run_dir) / line / ("receipt-%02d.json" % r)
        if path.exists():
            rows[r] = json.loads(path.read_text(encoding="utf-8"))
    return rows


def parent_states(key, run_dir, pkg):
    """还原每轮开局的父检查点、既有产物与账本：上一轮被采纳则用它的候选，否则沿用父产物。"""
    metric = cs.EXPECTED_METRICS[key]
    receipts = _receipts(run_dir, key, TOTAL_ROUNDS)
    if sorted(receipts) != list(range(1, TOTAL_ROUNDS + 1)):
        raise SystemExit("%s：需要 %s 下完整的 %d 份回执" % (key, run_dir, TOTAL_ROUNDS))
    history = [json.loads(line) for line in (Path(run_dir) / key / "history.jsonl").read_text(encoding="utf-8").splitlines()
               if line.strip()]
    # parent_metric 为 None 表示回执里没有（起点包）：构建记录时现算。
    parent, parent_metric, parent_id = Path(pkg) / CONFIG[key], None, "baseline-" + key
    ledger, earlier, states = [], [], {}
    for r in range(1, TOTAL_ROUNDS + 1):
        rec = receipts[r]
        # 未采纳的轮（新协议下不提交候选）两个字段都是空，不能算采纳
        adopted = bool(rec.get("artifact_id")) and (rec.get("finish") or {}).get("selected_artifact_id") == rec.get("artifact_id")
        states[r] = {"parent": parent, "parent_metric": parent_metric, "parent_id": parent_id,
                     "history": history[:r - 1], "ledger": list(ledger), "earlier": list(earlier)}
        saved = Path(run_dir) / key / ("round-%02d" % r) / "state" / cs.LEDGER_NAME
        if saved.exists():
            # 旧协议（单轮超参 + select=parent）写下的账本行没有 action 字段，不代表两段式下的历史
            ledger = [row for row in (json.loads(line) for line in saved.read_text(encoding="utf-8").splitlines() if line.strip())
                      if "action" in row]
        value = (rec.get("public") or {}).get(metric)
        if rec.get("artifact_id") and value is not None:
            earlier.append({"artifact_id": rec["artifact_id"], "metric": value})
        if adopted:
            parent = Path(rec["payload_dir"])
            if not parent.is_absolute():
                parent = ROOT / parent
            parent_metric, parent_id = value, rec["artifact_id"]
    return states


def _run(key, trial, train, validation, parent_path, datasets, stage_id, selection):
    recipe, groups = cs._recipe_for(key, trial, datasets)
    temporary = tempfile.TemporaryDirectory(prefix="sub-bench-",
                                           # Windows 下并行分片时临时目录偶发被占用（WinError 145），清理失败不应丢掉已算完的结局
                                           ignore_cleanup_errors=True)
    with temporary:
        out = Path(temporary.name) / "candidate"
        report = train_run(key, train, validation, out, resume=parent_path, epochs=trial["epochs"],
                           learning_rate=trial["learning_rate"], batch_size=trial["batch_size"],
                           stage_id=stage_id, selection=selection, datasets=datasets, recipe=recipe, sample_groups=groups)
        records = [json.loads(line) for line in (out / "history.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    return report, records


def build_state(key, r, state, datasets, config, primary, check=True, chain=1, curve_cache=None):
    curve_cache = {} if curve_cache is None else curve_cache
    train, validation = datasets
    rnd = _shim(key, train, validation, state["parent"])
    parent_path, _seed, summary = cs._public_summary(rnd, config, datasets)
    parent = Model.load(parent_path)
    direction = direction_of(key)
    local_parent = float(summary["local_parent_validation"][primary])
    platform_parent = state["parent_metric"] if state["parent_metric"] is not None else local_parent
    notes, _meta = cs._reference_notes(key, summary)
    earlier_ids = [item["artifact_id"] for item in state["earlier"]]
    # 回放时按生产口径重新生成请求体：这里只存 _plan_request 的入参（parent 用 parent_shape 还原）
    context = {"key": key, "round_index": r, "task": config["task"], "metric": primary, "direction": direction,
               "parent_id": state["parent_id"], "public_data": summary, "platform_parent_metric": platform_parent,
               "parent_metric": local_parent, "earlier": earlier_ids,
               "history_brief": [{name: item[name] for name in ("id", "round_index", "selected_artifact_id") if name in item}
                                 for item in state["history"][-5:]],
               "reference_notes": notes, "ledger_outcomes": cs._ledger_outcomes(state["ledger"], key)}
    parent_shape = {"hidden": parent.meta["hidden"], "epochs": parent.meta["epochs"], "steps": parent.meta["steps"],
                    "features": len(parent.meta["paths"]), "outputs": len(parent.meta["classes"])}
    max_epochs = max(cs.ALLOWED[key]["epochs"])
    cache_key = curve_cache_key(key, state, platform_parent, parent_shape)
    reused = cache_key in curve_cache
    if reused:
        curves, check_info = curve_cache[cache_key]
    else:
        curves, checked = {}, []
        for config_values in curve_configs(key):
            trial = {**config_values, "epochs": max_epochs}
            report, records = _run(key, trial, train, validation, parent_path, datasets, "bench-%s" % record_id(key, r, chain), "last")
            if len(records) != max_epochs:
                raise SystemExit("%s：曲线应有 %d 个 epoch，实得 %d" % (record_id(key, r, chain), max_epochs, len(records)))
            curves[option_key(config_values)] = {"epoch_seconds": report["training_seconds"] / max_epochs,
                                                 "initial_epochs": report["initial_epochs"],
                                                 "values": [float(item["validation"][primary]) for item in records]}
            if not check:
                continue
            # 曲线折算必须与生产口径直接跑出来的值同值：每种配置抽 best@最大轮数、last@中间轮数 各核对一次
            mid = sorted(cs.ALLOWED[key]["epochs"])[len(cs.ALLOWED[key]["epochs"]) // 2]
            for probe in ({**config_values, "epochs": max_epochs, "selection": "best"},
                          {**config_values, "epochs": mid, "selection": "last"}):
                report = _run(key, probe, train, validation, parent_path, datasets, "bench-check", probe["selection"])[0]
                derived = outcome(curves[option_key(config_values)], probe["epochs"], probe["selection"], direction)
                gap = abs(derived - float(report["validation_after"][primary]))
                checked.append(gap)
                if gap > 1e-9:
                    raise SystemExit("%s：曲线折算与直接续训不一致 %s：%.3e vs %.3e" % (
                        record_id(key, r, chain), option_key(probe), derived, report["validation_after"][primary]))
        check_info = {"trials": len(checked), "max_gap": max(checked) if checked else None}
        curve_cache[cache_key] = (curves, check_info)
    outcomes = outcomes_from(curves, key)
    table = {**outcomes, "parent": platform_parent, **{item["artifact_id"]: item["metric"] for item in state["earlier"]}}
    best = max(table, key=lambda name: table[name] if direction == "higher" else -table[name])
    gold = {"option": best, "value": table[best]}
    if best not in ("parent",) and best not in {item["artifact_id"] for item in state["earlier"]}:
        gold["trial"] = json.loads(best)
    return {"id": record_id(key, r, chain), "chain": chain,
            "split": "test" if r in test_rounds(key, TOTAL_ROUNDS, chain) else "dev",
            "dataset_key": key, "round_index": r, "metric": primary, "direction": direction,
            "space_sha256": space_digest(), "context": context, "parent_metric": platform_parent,
            "parent_shape": parent_shape,
            "earlier": state["earlier"], "curves": curves, "check": check_info,
            "gold": gold, "_reused": reused}


def finalize(out_dir=OUT_DIR):
    rows = []
    for path in sorted(Path(out_dir).glob("records_*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    stale = sorted({row.get("id") for row in rows if row.get("space_sha256") != space_digest() or "curves" not in row})
    if stale:
        raise SystemExit("这些记录是旧版决策空间下构建的，先删掉对应的 records_*.jsonl 再重建：%s" % stale[:5])
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit("记录重复：%s" % sorted({name for name in ids if ids.count(name) > 1}))
    rows.sort(key=lambda row: row["id"])
    if not rows:
        raise SystemExit("还没有任何记录：先跑 py tools\\build_submission_bench.py")
    text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    (Path(out_dir) / "bench.jsonl").write_bytes(text.encode("utf-8"))
    counts = {"%s/%s" % (row["dataset_key"], row["split"]): sum(
        1 for other in rows if (other["dataset_key"], other["split"]) == (row["dataset_key"], row["split"]))
        for row in rows}
    manifest = {"format": "harness.submission-bench.v2",
                "bench_sha256": "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
                "space_sha256": space_digest(),
                "space": {"allowed": {k: {n: list(v) for n, v in a.items()} for k, a in cs.ALLOWED.items()},
                          "defaults": cs.DEFAULTS, "selection": list(cs.SELECTION), "budget": cs.BUDGET,
                          "optional": optional_space(),
                          "hidden": "not benchmarked (widen trials are unscored in replay)",
                          "class_weight_factor": "A line: 12 listed vectors, one curve each; all-ones maps to the base curve"},
                "protocol": "plan/select two-phase; outcomes derived from per-epoch public validation curves",
                "records": len(rows), "counts": counts,
                "chains": sorted({row.get("chain", 1) for row in rows}),
                "ids": {key: sorted(row["id"] for row in rows if row["dataset_key"] == key) for key in CONFIG},
                "gold_select": dict(Counter(
                    "trial" if row["gold"].get("trial") else "parent" if row["gold"]["option"] == "parent" else "earlier"
                    for row in rows)),
                "max_check_gap": max((row["check"]["max_gap"] or 0.0) for row in rows),
                "split_by": "parent state (20% of each line per chain by id hash, test sealed)",
                "test_ids": sorted(row["id"] for row in rows if row["split"] == "test"),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (Path(out_dir) / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                                                 encoding="utf-8")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--line", required=True, choices=list(CONFIG))
    ap.add_argument("--rounds", default=",".join(str(r) for r in range(1, TOTAL_ROUNDS + 1)),
                    help="要构建的父状态轮次，逗号分隔；0 表示不构建、只合并")
    ap.add_argument("--tag", default="", help="记录文件名后缀（同一条线并行分片时各不相同）")
    ap.add_argument("--chain", type=int, default=1,
                    help="第几条本地十轮链：决定记录 id（sub-C-r01 / sub-C2-r01）、test 划分与缺省文件名后缀")
    ap.add_argument("--run", default=None, help="本地十轮回执目录（缺省 outputs/raw_agent_10_<line>）")
    ap.add_argument("--pkg", default=str(PKG))
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--no-finalize", action="store_true", help="只追加记录，不合并 bench.jsonl（分片并行时用）")
    ap.add_argument("--no-check", action="store_true", help="不抽档位直接续训核对曲线折算")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    key, chain = args.line, args.chain
    if chain < 1:
        raise SystemExit("--chain 从 1 开始")
    args.tag = args.tag or ("" if chain == 1 else "_c%d" % chain)
    target = out_dir / ("records_%s%s.jsonl" % (key, args.tag))
    done, curve_cache = set(), load_curve_cache(out_dir, key)
    for path in out_dir.glob("records_%s*.jsonl" % key):
        done |= {json.loads(line)["id"] for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}
    rounds = sorted(int(item) for item in args.rounds.split(",") if item.strip())
    if rounds != [0]:
        states = parent_states(key, str(_absolute(args.run or DEFAULT_RUN % key)), Path(args.pkg))
        config, primary = cs._profile(key), cs.EXPECTED_METRICS[key]
        public = Path(args.pkg) / CONFIG[key] / "public"
        datasets = cs._load_public(_shim(key, public / "train.jsonl", public / "validation.jsonl",
                                         Path(args.pkg) / CONFIG[key]), config)
        for r in rounds:
            if record_id(key, r, chain) in done:
                print("[%s] round %d 已存在，跳过" % (key, r), flush=True)
                continue
            started = datetime.now(timezone.utc)
            row = build_state(key, r, states[r], datasets, config, primary, check=not args.no_check,
                              chain=chain, curve_cache=curve_cache)
            reused = row.pop("_reused")            # 只用于日志，不进记录
            with target.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            print("[%s] round %d %s parent=%s gold=%s max_gap=%s 用时 %.0fs%s" % (
                key, r, row["split"], round(row["parent_metric"], 6), row["gold"]["option"], row["check"]["max_gap"],
                (datetime.now(timezone.utc) - started).total_seconds(),
                "（曲线复用同一父检查点）" if reused else ""), flush=True)
    if args.no_finalize:
        return
    print(json.dumps(finalize(out_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
