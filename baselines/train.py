"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import read_dataset, sha256
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import read_dataset, sha256
import numpy as np

ROOT = Path(__file__).resolve().parent


def metrics(model, data):
    predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def balanced_weights(labels):
    """每个类别（或分组）总权重相等，整体缩放到和为 n；无权时等价于全 1。"""
    labels = np.asarray(labels)
    _, inverse, counts = np.unique(labels, return_inverse=True, return_counts=True)
    return (len(labels) / (len(counts) * counts))[inverse]


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None,
              selection="best", datasets=None, recipe=None, sample_groups=None):
    """recipe: input_transform / target_cap / balanced，缺省即官方基线行为。"""
    recipe = dict(recipe or {})
    input_transform = recipe.get("input_transform", "none")
    target_cap = recipe.get("target_cap")
    if input_transform not in ("none", "l2", "regime"):
        raise ValueError("unsupported input transform")
    if target_cap is not None and (isinstance(target_cap, bool) or not isinstance(target_cap, (int, float))
                                   or not math.isfinite(target_cap) or target_cap <= 0):
        raise ValueError("target_cap must be a positive finite number or null")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if target_cap is not None and config["task"] != "regression":
        raise ValueError("target_cap only applies to regression")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    bearing_rul = config["profile"] == "B" and config["task"] == "regression"
    if bearing_rul and config.get("target_unit") != "minutes":
        raise ValueError("B RUL requires target_unit=minutes")
    if config["profile"] == "B" and config["task"] == "classification":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    if datasets is None:
        train = read_dataset(train_path, config["task"], classes)
        validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    else:
        # Already parsed by the caller in this round; parsing C twice costs seconds on a 2-core sandbox.
        train, validation = datasets
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    if train["paths"] != validation["paths"]:
        raise ValueError("feature schema changed")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if bearing_rul and resume and model.meta.get("target_unit") != "minutes":
        raise ValueError("B RUL checkpoint must use minutes")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    # 配方：输入变换改变时，逐特征 mean/scale 必须在“变换后的训练特征”上重新拟合（只用训练集）。
    if input_transform == "regime":
        from .regime import fit_regime

        model.meta["regime"] = fit_regime(train["x"], train["paths"])
    previous_transform = model.meta.get("input_transform", "none")
    model.meta["input_transform"] = input_transform
    model.meta["target_cap"] = target_cap
    if previous_transform != input_transform:
        model.fit_normalization(model.transformed(train["x"]))
    weights = None
    if recipe.get("balanced"):
        labels = train["y"] if config["task"] == "classification" else sample_groups
        if labels is None:
            raise ValueError("balanced regression training needs sample groups")
        weights = balanced_weights(labels)
    factors = recipe.get("class_weight_factor")
    if factors is not None:
        # 分类专用：在均衡权重上按类别再乘一个系数，顺序同 classes。
        if (config["task"] != "classification" or not isinstance(factors, list) or len(factors) != len(classes)
                or any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0 for v in factors)):
            raise ValueError("class_weight_factor must list one positive finite number per class")
        weights = balanced_weights(train["y"]) * np.asarray(factors, dtype=np.float64)[train["y"]]
    if bearing_rul:
        model.meta["target_unit"] = "minutes"
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    started = time.monotonic()
    records = []
    best_score, best_snapshot = None, None
    for _ in range(count):
        loss = model.fit(train["x"], train["y"], 1, weights)[0]
        validation_now = metrics(model, validation)
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": validation_now})
        score = validation_now["macro_f1"] if model.meta["task"] == "classification" else -validation_now["rmse"]
        if best_score is None or score > best_score:
            best_score = score
            best_snapshot = {"params": {k: v.copy() for k, v in model.params.items()},
                             "first": {k: v.copy() for k, v in model.first.items()},
                             "second": {k: v.copy() for k, v in model.second.items()},
                             "meta": dict(model.meta)}
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
    if selection == "best" and best_snapshot is not None:
        # 轮内最佳：回到验证指标最优的 epoch，避免末轮回退吃掉已有收益
        model.params = best_snapshot["params"]
        model.first = best_snapshot["first"]
        model.second = best_snapshot["second"]
        model.meta = best_snapshot["meta"]
        model.validate()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": metrics(model, validation),
                  "selection": {"mode": selection, "adopted_epoch": model.meta["epochs"]},
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": "Adam",
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0],
                      "normalization": "initial_training_mean_std" if input_transform == "none" else "input_%s_then_training_mean_std" % input_transform,
                      "input_transform": input_transform, "target_cap": target_cap, "balanced": bool(recipe.get("balanced")), "class_weight_factor": factors,
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"]},
                  "source_sha256": {name: sha256((ROOT / name).read_bytes()) for name in ("model.py", "data.py", "train.py", "predict.py")},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if bearing_rul:
            report.update(target_unit="minutes", target_origin="remaining_time_from_lifecycle",
                target_definition="(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0")
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        for attempt in range(6):
            try:
                os.replace(staging, output)
                break
            except PermissionError:
                # Windows Defender/索引器可能短暂占用新写入的目录，重试而不是让整轮失败。
                if attempt == 5:
                    raise
                time.sleep(0.5 * (attempt + 1))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--selection", choices=["best", "last"], default="best",
                        help="best=回到验证指标最优 epoch；last=保留最后一个 epoch")
    parser.add_argument("--label-provenance", help="Required only for historical B classification profiles: JSON with status and method")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance, selection=args.selection)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
