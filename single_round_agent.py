"""最小单轮 Agent：父模型验证集推理 → LLM 选择 continue/widen → 执行并提交一个候选。

官方入口通过 CONTEST_SUBMISSION=single_round_agent 使用本模块；预测复用现有实现。
"""
import hashlib
import json
import os
from pathlib import Path
import shutil

import numpy as np

from baselines.model import Model, checkpoint_digest
from baselines.train import metrics, train_run
from baselines.widen import expand_hidden
from contest_submission import (ALLOWED, DEFAULTS, PREDICT_ARGV, RECIPE, SELECTION, TASKS, _json_object,
                                _load_public, _parent_checkpoint, _profile, predict, predict_batch)

ROOT = Path(__file__).resolve().parent
PROMPT_CHANNEL = "single_round"


def _strategy_prompt():
    """读取单轮通道的 active 策略提示词；版本漂移或缺文件直接失败，不静默回退。"""
    root = ROOT / "prompts" / PROMPT_CHANNEL
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format") != "harness.prompt-registry.v1" or manifest.get("channel") != PROMPT_CHANNEL:
        raise ValueError("invalid %s prompt registry" % PROMPT_CHANNEL)
    version = manifest.get("active")
    entry = (manifest.get("versions") or {}).get(version)
    if not isinstance(entry, dict) or Path(entry.get("file", "")).name != entry.get("file"):
        raise ValueError("active %s prompt is not registered" % PROMPT_CHANNEL)
    raw = (root / entry["file"]).read_bytes()
    digest = "sha256:" + hashlib.sha256(raw).hexdigest()
    if digest != entry.get("sha256"):
        raise ValueError("%s prompt drifted from registry: %s" % (PROMPT_CHANNEL, version))
    return {"version": version, "sha256": digest, "text": raw.decode("utf-8")}


def _inference_summary(model, validation):
    """压缩真实推理结果；附少量样本，避免把整份验证集塞进模型上下文。"""
    predicted = model.predict(validation["x"])
    expected = validation["y"]
    result = {"rows": len(expected), "metrics": metrics(model, validation), "examples": []}
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        per_class = {}
        for index, name in enumerate(model.meta["classes"]):
            tp = int(np.sum((labels == index) & (expected == index)))
            fp = int(np.sum((labels == index) & (expected != index)))
            fn = int(np.sum((labels != index) & (expected == index)))
            per_class[name] = {"support": int(np.sum(expected == index)), "predicted": int(np.sum(labels == index)),
                               "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0}
        result["per_class"] = per_class
        for i in range(min(8, len(expected))):
            result["examples"].append({"id": validation["ids"][i], "answer": model.meta["classes"][expected[i]],
                                       "predicted": model.meta["classes"][labels[i]], "confidence": float(predicted[i, labels[i]])})
    else:
        values = predicted.reshape(-1)
        result["prediction"] = {name: float(value) for name, value in (
            ("mean", values.mean()), ("std", values.std()), ("min", values.min()), ("max", values.max()))}
        result["target"] = {name: float(value) for name, value in (
            ("mean", expected.mean()), ("std", expected.std()), ("min", expected.min()), ("max", expected.max()))}
        for i in range(min(8, len(expected))):
            result["examples"].append({"id": validation["ids"][i], "answer": float(expected[i]), "predicted": float(values[i])})
    return result


def _policy_space(key, parent_hidden):
    hidden = [value for value in (32, 48, 64, 96, 128) if value > parent_hidden]
    space = {"actions": ["continue"] + (["widen"] if hidden else []), "hidden": hidden}
    space.update({name: list(values) for name, values in ALLOWED[key].items()})
    space["selection"] = list(SELECTION)
    return space


def _decision(text, key, parent_hidden):
    value = _json_object(text)
    if value is None:
        raise ValueError("model reply is not a single JSON object")
    required = set(DEFAULTS[key]) | {"action"}
    action = value.get("action")
    if action not in ("continue", "widen"):
        raise ValueError("action must be continue or widen")
    if action == "widen":
        required.add("hidden")
    missing = sorted(required - set(value))
    extra = sorted(set(value) - required)
    if missing or extra:
        raise ValueError("policy fields mismatch: missing=%s extra=%s" % (missing, extra))
    decision = {"action": action}
    for name, default in DEFAULTS[key].items():
        candidate = value[name]
        allowed = SELECTION if name == "selection" else ALLOWED[key][name]
        if isinstance(candidate, bool) or not isinstance(candidate, type(default)) or candidate not in allowed:
            raise ValueError("parameter %s=%r outside allowed %r" % (name, candidate, allowed))
        decision[name] = candidate
    if action == "widen":
        hidden = value["hidden"]
        options = _policy_space(key, parent_hidden)["hidden"]
        if isinstance(hidden, bool) or not isinstance(hidden, int) or hidden not in options:
            raise ValueError("hidden=%r outside allowed %r" % (hidden, options))
        decision["hidden"] = hidden
    return decision


def _copy_sources(candidate, profile_path, key):
    names = sorted(path.relative_to(ROOT / "baselines").as_posix() for path in (ROOT / "baselines").glob("*.py"))
    for name in names:
        destination = candidate / "baselines" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "baselines" / name, destination)
    config_out = candidate / "baselines" / "configs" / (key + ".json")
    config_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(profile_path, config_out)
    for name in ("contest_submission.py", "single_round_agent.py"):
        shutil.copyfile(ROOT / name, candidate / name)
    return ["baselines/" + name for name in names] + ["baselines/configs/" + key + ".json",
                                                       "contest_submission.py", "single_round_agent.py"]


def train(rnd):
    key = rnd.dataset_key
    config = _profile(key)
    datasets = _load_public(rnd, config)
    train_data, validation = datasets
    parent_path = _parent_checkpoint(rnd)
    parent = Model.load(parent_path)
    parent_digest = checkpoint_digest(parent_path)
    inference = _inference_summary(parent, validation)
    policy_space = _policy_space(key, parent.meta["hidden"])
    request = {"dataset_key": key, "round_index": rnd.round_index, "task": config["task"],
               "parent": {"checkpoint_sha256": parent_digest, "hidden": parent.meta["hidden"],
                          "epochs": parent.meta["epochs"], "steps": parent.meta["steps"]},
               "validation_inference": inference, "policy_space": policy_space}
    history = rnd.history()
    prompt = _strategy_prompt()
    receipt = rnd.model([{"role": "system", "content": prompt["text"]},
                         {"role": "user", "content": json.dumps(request, ensure_ascii=False, sort_keys=True)}],
                        max_tokens=min(512, rnd.max_output_tokens), temperature=0)
    decision = _decision(receipt.text, key, parent.meta["hidden"])
    work = Path(os.environ.get("CONTEST_WORKSPACE") or getattr(rnd, "work", None) or os.environ.get("CONTEST_WORK", "/workspace"))
    work.mkdir(parents=True, exist_ok=True)
    new_hidden = decision.get("hidden", parent.meta["hidden"])
    runtime_profile = dict(config)
    runtime_profile["hidden"] = new_hidden
    profile_path = work / "profile.json"
    profile_path.write_text(json.dumps(runtime_profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    resume_path = parent_path
    migration = None
    if decision["action"] == "widen":
        resume_path = work / "expanded_parent" / "checkpoint.npz"
        migration = expand_hidden(parent, new_hidden, resume_path)
    candidate = work / "candidate"
    recipe = {**RECIPE[key], **({"target_cap": decision["target_cap"]} if "target_cap" in decision else {})}
    report = train_run(str(profile_path), rnd.data.train_path, rnd.data.validation_path, candidate,
                       resume=resume_path, epochs=decision["epochs"], learning_rate=decision["learning_rate"],
                       batch_size=decision["batch_size"], stage_id="single-round-%d" % rnd.round_index,
                       selection=decision["selection"], datasets=datasets, recipe=recipe)
    code_paths = _copy_sources(candidate, profile_path, key)
    provenance = {"prompt_channel": PROMPT_CHANNEL, "prompt_version": prompt["version"],
                  "prompt_sha256": prompt["sha256"], "model_call_id": receipt.call_id}
    configuration = {"dataset_key": key, **decision, "parent_hidden": parent.meta["hidden"],
                     "weight_migration": migration, "parent_checkpoint_sha256": parent_digest, **provenance}
    record = {**provenance, "model_reply_excerpt": receipt.text[:2000], "decision": decision,
              "validation_inference": inference, "policy_space": policy_space, "weight_migration": migration,
              "parent_checkpoint_sha256": parent_digest, "checkpoint_sha256": report["checkpoint_sha256"]}
    (candidate / "decision.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    hypothesis = "用父模型公开验证集推理结果选择%s策略，并保留旧检查点状态续训。" % decision["action"]
    change_summary = "action=%s, hidden %d→%d, epochs=%d, lr=%g, batch=%d" % (
        decision["action"], parent.meta["hidden"], new_hidden, decision["epochs"],
        decision["learning_rate"], decision["batch_size"])
    submitted = rnd.submit_candidate(candidate, hypothesis=hypothesis, change_summary=change_summary,
                                     configuration=configuration, seed=parent.meta["seed"],
                                     checkpoint_paths=["checkpoint.npz"], code_paths=code_paths, predict_argv=PREDICT_ARGV)
    state = Path(rnd.state_workspace(str(work / "state")))
    state_record = {"format": "single-round-agent-state.v1", "dataset_key": key, "round_index": rnd.round_index,
                    "configuration": configuration, "candidate_summary": submitted.get("summary"),
                    "training": {"initial_epochs": report["initial_epochs"], "final_epochs": report["final_epochs"],
                                 "initial_steps": report["initial_steps"], "final_steps": report["final_steps"]}}
    (state / "latest.json").write_text(json.dumps(state_record, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                                       encoding="utf-8")
    rnd.save_state(state)
    rnd.finish(selected_artifact_id=submitted["artifact_id"], hypothesis=hypothesis, change_summary=change_summary,
               reason="本轮依据父模型真实验证集推理和模型回复执行 %s；候选公开摘要由平台返回。" % decision["action"],
               configuration=configuration, seed=parent.meta["seed"],
               history_ids=[item["id"] for item in history], model_call_ids=list(rnd.call_ids))


__all__ = ["TASKS", "train", "predict", "predict_batch", "expand_hidden"]
