"""B 线基线方案：balanced 采样 + 小 MLP；agent 可以直接修改这里的参数或逻辑。"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HARNESS_ROOT = os.environ.get("HARNESS_ROOT") or str(Path(__file__).resolve().parents[3])
sys.path.insert(0, HARNESS_ROOT)

from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="candidate")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=48)
    ap.add_argument("--cap", type=int, default=150, help="每个轴承最多采多少行；<=0 表示不限制")
    ap.add_argument("--seed", type=int, default=int(os.environ.get("LAB_SEED", "123")),
                    help="平台随机下发的种子通过环境变量 LAB_SEED 传入")
    ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--holdout", default=None, help="留一轴承：训练时排除该轴承，只评它")
    ap.add_argument("--no-save", action="store_true", help="留一评分时不写 checkpoint")
    args = ap.parse_args()

    train = read_dataset(os.environ["LAB_TRAIN"], "regression")
    val = None if args.holdout else read_dataset(
        os.environ["LAB_VAL"], "regression", expected_paths=train["paths"])

    x, y, ids = train["x"], train["y"], train["ids"]
    bearing = np.asarray([str(row_id).split("_s")[0].replace("xjtu_", "") for row_id in ids])
    if args.holdout:
        mask = bearing != args.holdout
        x, y = x[mask], y[mask]
    if args.cap > 0:
        rng = np.random.default_rng(args.seed)
        groups: dict[str, list[int]] = {}
        for i, row_id in enumerate(ids if not args.holdout else [r for r, keep in zip(ids, mask) if keep]):
            groups.setdefault(str(row_id).split("_s")[0].replace("xjtu_", ""), []).append(i)
        keep: list[int] = []
        for rows in groups.values():
            rng.shuffle(rows)
            keep.extend(rows[: args.cap])
        keep_arr = np.asarray(sorted(keep))
        x, y = x[keep_arr], y[keep_arr]

    model = Model("regression", train["paths"], [], x, y, hidden=args.hidden,
                  seed=args.seed, learning_rate=args.lr, batch_size=args.batch)
    model.fit(x, y, args.epochs)

    if args.holdout:
        mask_out = bearing == args.holdout
        pred = model.predict(train["x"][mask_out]).reshape(-1)
        score = float(np.sqrt(np.mean((pred - train["y"][mask_out]) ** 2)))
        print(json.dumps({"metric": "rmse", "score": round(score, 6),
                          "holdout": args.holdout, "rows": int(mask_out.sum())}, ensure_ascii=False))
        return 0

    if args.no_save:
        pred = model.predict(val["x"]).reshape(-1)
        score = float(np.sqrt(np.mean((pred - val["y"]) ** 2)))
        print(json.dumps({"metric": "rmse", "score": round(score, 6), "rows": int(len(y))},
                         ensure_ascii=False))
        return 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "checkpoint.npz"
    if ckpt.exists():
        ckpt.unlink()
    model.save(ckpt)

    pred = model.predict(val["x"]).reshape(-1)
    rmse = float(np.sqrt(np.mean((pred - val["y"]) ** 2)))
    print(json.dumps({"metric": "rmse", "score": round(rmse, 6), "rows": int(len(y)),
                      "checkpoint": str(ckpt)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
