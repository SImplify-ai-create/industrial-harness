"""把闭环记录整理成"冻结决策基准集"：按观测分组、组内选最优动作、按组划分 dev/test。

来源可以是多份 schema 一致的 JSONL：
- cpu-a 的 canonical record（decision-data/records.jsonl，线上真实闭环）；
- counterfactual_bench.py 产出的反事实对照（benchmarks/decision/counterfactual.jsonl）。
两份按 id 去重后合并，观测分组与 split 全程只看观测内容，不看来源。

标签口径（从严）
- gold_action 只在同一观测下有 ≥2 个不同动作、且最好动作的 Δmacro_f1 > 0 时给出；
- 其余一律 gold_action=null，并记 label_quality，不把"当时选的"冒充"最优的"。
- 划分按观测分组做，同一观测的所有记录只会落在同一个 split，避免信息泄漏。
"""
import argparse
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PKG = os.environ.get("CONTEST_PKG_ROOT", r"D:\信我全队\20261125-harnessv2\20261125-qwen训练")
OUT_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "decision"
DEFAULT_SOURCES = [str(Path(DEFAULT_PKG) / "cpu-a-guide-20261110-v1" / "decision-data" / "records.jsonl"),
                   str(OUT_DIR / "counterfactual.jsonl")]
TARGET_SIZE = 90          # 扩容目标：总记录数
MIN_TEST_RECORDS = 20     # 门禁 G2 需要的最小 test 规模


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def observation_key(observation):
    return hashlib.sha256(json.dumps(observation, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def load_records(paths):
    """读入一份或多份 JSONL；按 id 去重。同 id 的记录只要状态与结局一致就算同一次实验
    （起点路径、耗时这类记账字段可以不同）；状态或结局对不上才是真冲突，报错。"""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    rows, seen, merged = [], {}, 0
    for path in paths:
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for field in ("id", "state", "targets", "meta"):
                if field not in row:
                    raise ValueError("%s line %d: missing %s" % (path, number, field))
            previous = seen.get(row["id"])
            if previous is not None:
                if not same_trial(previous, row):
                    raise ValueError("conflicting duplicate record id: %s" % row["id"])
                merged += 1
                continue
            seen[row["id"]] = row
            rows.append(row)
    if not rows:
        raise ValueError("no records found")
    if merged:
        print("[dedupe] %d 条同 id 记录与已有记录是同一次实验，已合并" % merged)
    return rows


def same_trial(a, b):
    """两次试次是否等价：状态、标签、决策与结局指标全部一致。"""
    fields = ("before_macro_f1", "after_macro_f1", "outcome", "decision", "crash_boost")
    return (a["state"] == b["state"] and a["targets"] == b["targets"]
            and all(a["meta"].get(f) == b["meta"].get(f) for f in fields))


def build(rows, test_groups, pinned_dev=None):
    """返回 (bench records, 统计)。

    test_groups: 显式指定 test 组（测试用）；pinned_dev: 必须留在 dev 的组（已用于
    提示词选择的评估切片所在组，防止重切分时把"看过的样本"漏进 test）。
    """
    groups = {}
    for row in rows:
        groups.setdefault(observation_key(row["state"]["observation"]), []).append(row)

    ordered = sorted(groups)
    info = {}
    for group_id in ordered:
        members = groups[group_id]
        actions = {row["targets"]["action"]["label"] for row in members}
        delta_of = {row["id"]: row["meta"]["after_macro_f1"] - row["meta"]["before_macro_f1"] for row in members}
        best = max(members, key=lambda row: delta_of[row["id"]])
        best_delta = delta_of[best["id"]]
        if len(actions) >= 2 and best_delta > 0:
            gold, label = best["targets"]["action"]["label"], "contrast_best_positive"
        elif len(actions) >= 2:
            gold, label = None, "contrast_without_positive"
        else:
            gold, label = None, "single_action"
        info[group_id] = {"gold": gold, "label": label, "delta_of": delta_of}

    if not test_groups:
        # 按 gold 动作分层抽 20% 的组，保证 test 覆盖三类动作；已看过的组强制留在 dev。
        pinned = set(pinned_dev or ())
        buckets = {}
        for group_id in ordered:
            if group_id in pinned:
                continue
            buckets.setdefault(info[group_id]["gold"] or "none", []).append(group_id)
        test_groups = set()
        for label in sorted(buckets):
            members = sorted(buckets[label])
            count = max(1, math.ceil(len(members) * 0.2))
            test_groups.update(members[-count:])
        # 兜底：test 条数不足时补组，但至少保留 20% 的组给 dev
        min_dev = max(1, len(ordered) // 5)
        while sum(len(groups[g]) for g in test_groups) < MIN_TEST_RECORDS:
            pool = [g for g in ordered if g not in test_groups and g not in pinned]
            if len(pool) <= min_dev:
                break
            test_groups.add(max(pool, key=lambda g: (len(groups[g]), g)))

    bench, quality = [], Counter()
    for group_id in ordered:
        members = groups[group_id]
        gold, label = info[group_id]["gold"], info[group_id]["label"]
        delta_of = info[group_id]["delta_of"]
        quality[label] += len(members)
        for row in members:
            delta = delta_of[row["id"]]
            bench.append({
                "id": row["id"],
                "split": "test" if group_id in test_groups else "dev",
                "observation_group": group_id[:16],
                "observation": row["state"]["observation"],
                "history": row["state"]["history"],
                "actual_action": row["targets"]["action"]["label"],
                "outcome": row["meta"]["outcome"],
                "before_macro_f1": row["meta"]["before_macro_f1"],
                "after_macro_f1": row["meta"]["after_macro_f1"],
                "delta": delta,
                "gold_action": gold,
                "label_quality": label,
                "source_record_id": row["id"],
                "source": row["meta"]["source"],
                "source_cycle": row["state"]["observation"].get("state", {}).get("cycles_done"),
            })
    test_gold = Counter(row["gold_action"] for row in bench if row["split"] == "test" and row["gold_action"])
    stats = {"groups": len(ordered), "test_groups": sorted(g[:16] for g in test_groups),
             "label_quality": dict(quality),
             "gold_defined": sum(1 for row in bench if row["gold_action"]),
             "dev": sum(1 for row in bench if row["split"] == "dev"),
             "test": sum(1 for row in bench if row["split"] == "test"),
             "test_gold": dict(test_gold)}
    return bench, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", default=DEFAULT_SOURCES,
                        help="一份或多份 schema 一致的 JSONL；默认合并线上闭环与反事实对照")
    parser.add_argument("--out", default=str(OUT_DIR))
    args = parser.parse_args()

    source_paths = [Path(path) for path in args.records]
    sources = [{"path": str(path), "sha256": digest(path.read_bytes()),
                "records": sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())}
               for path in source_paths]
    rows = load_records(source_paths)
    # 已被提示词自进化用作 dev 评估切片的组必须留在 dev，防止重切分把"看过的样本"漏进 test
    slice_path = Path(args.out) / "eval_slice.json"
    pinned = set()
    if slice_path.exists():
        frozen_ids = set(json.loads(slice_path.read_text(encoding="utf-8")).get("ids", []))
        pinned = {observation_key(row["state"]["observation"]) for row in rows if row["id"] in frozen_ids}
    bench, stats = build(rows, set(), pinned)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bench_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in bench)
    (out_dir / "bench.jsonl").write_bytes(bench_text.encode("utf-8"))

    all_gold = {row["gold_action"] for row in bench if row["gold_action"]}
    missing_in_test = sorted(all_gold - set(stats["test_gold"]))
    ready = (len(bench) >= TARGET_SIZE and stats["test"] >= MIN_TEST_RECORDS and not missing_in_test)
    manifest = {
        "format": "harness.decision-bench.v1",
        "source": {"paths": [item["path"] for item in sources], "records": len(rows),
                   "sha256": digest("".join(item["sha256"] for item in sources).encode("utf-8"))},
        "sources": sources,
        "bench_sha256": digest(bench_text.encode("utf-8")),
        "counts": {"records": len(bench), "dev": stats["dev"], "test": stats["test"],
                   "observation_groups": stats["groups"], "gold_defined": stats["gold_defined"],
                   "test_gold": stats["test_gold"],
                   "by_source": dict(Counter(row["source"] for row in bench))},
        "label_quality": stats["label_quality"],
        "split_by": "observation group (no observation spans dev and test)",
        "test_groups": stats["test_groups"],
        "target_size": TARGET_SIZE,
        "min_test_records": MIN_TEST_RECORDS,
        "status": "ready" if ready else "provisional_undersized",
        "gate_g2": {
            "requirement": "prompt vN 在 test 上 action accuracy 比 v1 高 ≥5pt、schema error=0、token/决策 ≤1.2×",
            "status": "open" if ready else "blocked",
            "reason": "基准 %d 条 / %d 个观测，test %d 条（要求 ≥%d 且总量 ≥%d），test gold=%s%s"
                      % (len(bench), stats["groups"], stats["test"], MIN_TEST_RECORDS, TARGET_SIZE,
                         stats["test_gold"], "" if not missing_in_test else "，缺动作：%s" % ",".join(missing_in_test)),
        },
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"bench_sha256": manifest["bench_sha256"], **manifest["counts"],
                      "label_quality": manifest["label_quality"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
