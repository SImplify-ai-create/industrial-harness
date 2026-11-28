# -*- coding: utf-8 -*-
"""给任意 checkpoint 算公开指标与代理口径（不读隐藏集）。选型/回归都用它，避免各写一套。

用法：
  py tools\\eval_candidate.py --line A --ckpt <checkpoint.npz>
  py tools\\eval_candidate.py --line B --ckpt <checkpoint.npz> --lobo-epochs 15 --lr 0.003 --bs 128 --cap 400
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model  # noqa: E402
from baselines.proxy import balanced_proxy, bearing_lobo  # noqa: E402
from baselines.train import metrics  # noqa: E402

PKG = Path(os.environ.get("CONTEST_PKG_ROOT", str(REPO.parent)))
PACKAGE = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1", "C": "cpu-c-guide-20261110-v1"}


def load_public(line):
    config = json.loads((REPO / "baselines" / "configs" / (line + ".json")).read_text(encoding="utf-8"))
    extra = {"classes": config["classes"]} if config["task"] == "classification" else {}
    package = PKG / PACKAGE[line] / "public"
    train = read_dataset(package / "train.jsonl", config["task"], **extra)
    validation = read_dataset(package / "validation.jsonl", config["task"], expected_paths=train["paths"], **extra)
    return train, validation


def evaluate(line, checkpoint, datasets=None):
    train, validation = datasets or load_public(line)
    model = Model.load(checkpoint)
    result = {"line": line, "public": metrics(model, validation), "recipe": {k: model.meta.get(k) for k in ("input_transform", "target_cap")}}
    if line == "A":
        result["proxy"] = balanced_proxy(model, validation["x"], validation["y"])
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=list(PACKAGE))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--lobo-epochs", type=int)
    ap.add_argument("--lr", type=float)
    ap.add_argument("--bs", type=int)
    ap.add_argument("--cap", type=float, default=None)
    args = ap.parse_args()
    train, validation = load_public(args.line)
    result = evaluate(args.line, args.ckpt, (train, validation))
    if args.line == "B" and args.lobo_epochs:
        model = Model.load(args.ckpt)
        result["proxy"] = bearing_lobo(train, validation, hidden=model.meta["hidden"], seed=model.meta["seed"], epochs=args.lobo_epochs,
                                       learning_rate=args.lr, batch_size=args.bs, target_cap=args.cap)
        result["proxy"].pop("per_group_rmse", None)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
