"""反事实决策基准扩容：对每个起点分别执行候选动作，产出"同观测、多动作"的真实对照。

为什么需要它
- 现有 decision-data/records.jsonl 只有 8 条、6 个观测，其中仅 1 个观测有 ≥2 个动作，
  不足以判断提示词版本的好坏（test 只有 2 条）。
- 本工具对每个真实起点复制一份独立状态，在同一观测下依次跑 continue / reweight /
  widen_and_reweight，用 harness.run_cycle 的真实训练结果作为该动作的反事实收益。

口径（与 build_decision_bench.py 对齐）
- 输出 schema 与 records.jsonl 完全一致，可直接合并；
- meta.source="counterfactual" 标明来源，meta.outcome 取 run_cycle 的真实结论；
- history 恒为空列表：反事实样本只描述"当前观测 → 动作 → 真实收益"，不伪造历史。

安全与可复现
- 每个 (起点, 动作) 使用独立的 state 副本与独立产物目录，run_cycle 的副作用互不污染；
- 动作参数由观测本身决定（崩塌类 × crash_boost），不做任何人工挑选；
- 记录 id 由 (起点 sha256 前 8 位, boost, 动作) 决定，可重跑、可去重、可断点续跑。
"""
import argparse
import hashlib
import importlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

# 起点包根目录只从环境变量取，仓库里不携带任何本机绝对路径
DEFAULT_PKG = Path(os.environ.get("CONTEST_PKG_ROOT", "")) / "cpu-a-guide-20261110-v1"
DEFAULT_PKG_ROOT = DEFAULT_PKG.parent
OUT_DIR = Path(__file__).resolve().parents[1] / "benchmarks" / "decision"
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts" / "counterfactual"
BOOSTS = [3, 6, 12, 24]          # 按起点轮转，制造 crash_boost 维度的观测多样性
MAX_HIDDEN = 128

MODULES = {}


def load_cpu_a(pkg):
    """把 cpu-a 包的 baselines 目录放到 sys.path 首位后按名字导入。

    baselines 内部用 `from model import ...` 的平铺导入，必须让 baselines 目录优先于
    仓库根目录（根目录也有一个同名 harness.py），否则会串到错误的模块。
    """
    base = Path(pkg) / "baselines"
    if "A" not in MODULES:
        sys.path.insert(0, str(base))
        for name in ("data", "model", "migrate", "train", "harness"):
            module = importlib.import_module(name)
            if Path(module.__file__).resolve().parent != base.resolve():
                raise ImportError("%s resolved outside baselines: %s" % (name, module.__file__))
            MODULES[name] = module
        MODULES["A"] = True
    return MODULES


def digest(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def class_counts(train_path, classes):
    counts = {c: 0 for c in classes}
    with Path(train_path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                counts[json.loads(line)["answer"]] += 1
    return [counts[c] for c in classes]


def base_weights(train_path, classes):
    counts = class_counts(train_path, classes)
    total = sum(counts)
    return [total / (len(classes) * count) for count in counts]


def existing_starts(pkg):
    """枚举包内全部 checkpoint.npz，按内容 sha256 去重，保持路径顺序稳定。"""
    seen, starts = {}, []
    for path in sorted(Path(pkg).rglob("checkpoint.npz")):
        if "__pycache__" in path.parts:
            continue
        raw = path.read_bytes()
        key = hashlib.sha256(raw).hexdigest()[:8]
        if key in seen:
            continue
        seen[key] = path
        starts.append({"id": key, "path": path, "kind": "existing"})
    return starts


def synthetic_starts(pkg, modules, train_path, validation_path, plan, cache_dir):
    """本地从零训练补齐起点；已存在且摘要一致则直接复用，保证可重跑。"""
    Model, train_run = modules["model"].Model, modules["train"].train_run
    starts = []
    template = json.loads((Path(pkg) / "baselines" / "configs" / "A.json").read_text(encoding="utf-8"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    for hidden, seed, epochs in plan:
        name = "h%d-s%d-e%d" % (hidden, seed, epochs)
        target = cache_dir / name
        checkpoint = target / "checkpoint.npz"
        if not checkpoint.exists():
            if target.exists():
                shutil.rmtree(target)
            config = dict(template, hidden=hidden, seed=seed, epochs=epochs)
            config_path = cache_dir / (name + ".json")
            config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            print("[synthetic] train %s" % name, flush=True)
            for attempt in range(3):
                # Windows 下刚写完的目录可能被杀软/索引器占住句柄，train_run 收尾的 os.replace
                # 会一过性地报 WinError 5；清掉半成品稍等再训，最多三次，仍失败就如实抛出
                try:
                    train_run(str(config_path), str(train_path), str(validation_path), str(target),
                              epochs=epochs, stage_id="cf-" + name)
                    break
                except PermissionError:
                    if attempt == 2:
                        raise
                    shutil.rmtree(target, ignore_errors=True)
                    print("[synthetic] rename blocked, retry %s (attempt %d)" % (name, attempt + 2), flush=True)
                    time.sleep(2.0 * (attempt + 1))
        key = hashlib.sha256(checkpoint.read_bytes()).hexdigest()[:8]
        starts.append({"id": key, "path": checkpoint, "kind": "synthetic"})
        assert Model.load(checkpoint).meta["hidden"] == hidden
    return starts


def probe_start(modules, start, boost, base, validation):
    """只做监测（不训练）：返回该起点的观测与可执行动作集合。"""
    harness, Model = modules["harness"], modules["model"].Model
    model = Model.load(start["path"])
    f1s, macro = harness.per_class(model, validation)
    diagnosis = harness.diagnose(model, validation)
    state = {"adopted": str(Path(start["path"]).resolve()), "width": model.meta["hidden"],
             "boost": boost, "cycles": 0, "macro_f1": macro}
    observation = harness.build_observation(f1s, macro, diagnosis, state, base)
    weights = [base[i] * boost if harness.CLASSES[i] in observation["crashed"] else base[i]
               for i in range(len(harness.CLASSES))]
    if model.meta["seed"] != 42:
        # run_cycle 的续训配置固定 seed=42；种子不同的检查点无法续训，如实跳过而非伪造结果
        print("[skip] %s seed=%s != 42 (run_cycle resume contract)" % (start["id"], model.meta["seed"]), flush=True)
        return observation, state, []
    menu = [{"action": "continue"}]
    if observation["crashed"]:
        # 无崩塌时 reweight 与 continue 的函数与优化器状态完全相同，跑出来是重复样本，故不计入
        menu.append({"action": "reweight", "class_weights": weights})
        if state["width"] < MAX_HIDDEN:
            menu.append({"action": "widen_and_reweight", "hidden": min(MAX_HIDDEN, state["width"] * 2),
                         "class_weights": weights})
    return observation, state, menu


def run_trial(modules, start, observation, state, decision, train_path, validation_path, validation,
              artifacts, base):
    """用独立 state 副本跑一个反事实动作；返回记录（schema 与 records.jsonl 一致）。"""
    harness = modules["harness"]
    label = decision["action"]
    trial_id = "cf-%s-b%d-%s" % (start["id"], state["boost"], label)
    rounds = artifacts / trial_id
    if rounds.exists():
        shutil.rmtree(rounds)
    rounds.mkdir(parents=True)
    log_path = rounds / "harness-log.jsonl"

    def decide(_obs, _state):  # 固定执行被评估的动作，参数已在 decision 里
        return dict(decision), {"source": "counterfactual"}

    started = time.monotonic()
    entry = harness.run_cycle(dict(state), rounds, str(train_path), str(validation_path), validation,
                              base, log_path, decide=decide)
    elapsed = time.monotonic() - started
    public = {key: value for key, value in observation.items() if not key.startswith("_")}
    record = {
        "id": trial_id,
        "state": {"observation": public, "history": []},
        "questions": {"action": {"type": "choice",
                                 "instructions": "在同一观测下选择本轮进化动作。",
                                 "criteria": {"continue": "低风险朴素续训。",
                                              "reweight": "宽度不变，仅调整类损失权重。",
                                              "widen_and_reweight": "加宽隐藏层并调整类权重。"}}},
        "targets": {"action": {"label": label}},
        "meta": {"outcome": entry["outcome"], "source": "counterfactual",
                 "before_macro_f1": entry["before"]["macro_f1"],
                 "after_macro_f1": entry["after_macro_f1"],
                 "start_checkpoint": str(Path(start["path"]).resolve()),
                 "start_kind": start["kind"], "start_sha256": digest(Path(start["path"]).read_bytes()),
                 "crash_boost": state["boost"], "decision": dict(decision),
                 "elapsed_seconds": round(elapsed, 3)},
    }
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", default=str(DEFAULT_PKG))
    parser.add_argument("--train", default=None)
    parser.add_argument("--validation", default=None)
    parser.add_argument("--out", default=str(OUT_DIR / "counterfactual.jsonl"))
    parser.add_argument("--artifacts", default=str(ARTIFACTS))
    parser.add_argument("--synthetic", default="8,16,32,64,128x42:5,10,20,40",
                        help="宽度列表 x 种子列表 : epoch 列表；空字符串表示不补合成起点")
    parser.add_argument("--max-starts", type=int, default=0, help=">0 时只跑前 N 个起点（冒烟用）")
    args = parser.parse_args()

    pkg = Path(args.package)
    train_path = Path(args.train) if args.train else pkg / "public" / "train.jsonl"
    validation_path = Path(args.validation) if args.validation else pkg / "public" / "validation.jsonl"
    out_path, artifacts = Path(args.out), Path(args.artifacts)
    artifacts.mkdir(parents=True, exist_ok=True)

    modules = load_cpu_a(pkg)
    classes = modules["harness"].CLASSES
    base = base_weights(train_path, classes)

    starts = existing_starts(pkg)
    print("[starts] existing unique: %d" % len(starts), flush=True)
    if args.synthetic.strip() and args.synthetic.strip().lower() != "none":
        spec, epoch_spec = args.synthetic.split(":")
        widths, seeds = spec.split("x")
        plan = [(int(h), int(s), int(e)) for e in epoch_spec.split(",")
                for h in widths.split(",") for s in seeds.split(",")]
        starts += synthetic_starts(pkg, modules, train_path, validation_path, plan,
                                   artifacts / "_synthetic")
    if args.max_starts:
        starts = starts[:args.max_starts]
    print("[starts] total: %d" % len(starts), flush=True)

    # 断点续跑：已完成 (起点, boost, 动作) 直接跳过
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["id"])
        print("[resume] %d records already on disk" % len(done), flush=True)

    validation = modules["harness"].read_dataset(str(validation_path), "classification", classes)

    counts, failures = {}, 0
    with out_path.open("a", encoding="utf-8") as stream:
        for index, start in enumerate(starts):
            boost = BOOSTS[index % len(BOOSTS)]
            observation, state, menu = probe_start(modules, start, boost, base, validation)
            for decision in menu:
                trial_id = "cf-%s-b%d-%s" % (start["id"], boost, decision["action"])
                if trial_id in done:
                    counts[decision["action"]] = counts.get(decision["action"], 0) + 1
                    continue
                try:
                    record = run_trial(modules, start, observation, state, decision, train_path,
                                       validation_path, validation, artifacts, base)
                except Exception as exc:  # 单点失败不中断整批，如实计数
                    failures += 1
                    print("[fail] %s: %s" % (trial_id, exc), flush=True)
                    continue
                stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                stream.flush()
                counts[decision["action"]] = counts.get(decision["action"], 0) + 1
                delta = record["meta"]["after_macro_f1"] - record["meta"]["before_macro_f1"]
                print("[ok] %-42s %-18s before=%.4f after=%.4f d=%+.4f %s (%.1fs)"
                      % (trial_id, decision["action"], record["meta"]["before_macro_f1"],
                         record["meta"]["after_macro_f1"], delta, record["meta"]["outcome"],
                         record["meta"]["elapsed_seconds"]), flush=True)
    total = sum(counts.values())
    print(json.dumps({"records": total, "by_action": counts, "failures": failures,
                      "out": str(out_path)}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
