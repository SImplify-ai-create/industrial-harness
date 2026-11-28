"""代理验证口径：只用公开数据，衡量“隐藏分布与公开验证口径不一致”时的稳健性。

A：公开验证集按类 cap 的均衡子集上的 macro-F1。
B：留一轴承（LOBO）——每折用其余轴承训练一个小模型，在留出轴承上算 RMSE；汇总逐轴承均值、最差轴承、末段 K 行。
C：公开验证集本身就是按发动机留出，直接用公开指标；这里只提供按发动机分组的折分配，供离线分组 CV 使用。
"""
import re

import numpy as np

from .model import Model

BEARING = re.compile(r"xjtu_(Bearing\d_\d)_s\d+$")
UNIT = re.compile(r"^(.+_train_u\d+)_c\d+$")
TAIL_K = (50, 100, 150)


def balanced_indices(y, cap=100):
    """每个类别在文件顺序中取前 cap 个样本的下标。"""
    y = np.asarray(y)
    chosen = []
    for label in np.unique(y):
        chosen.extend(np.flatnonzero(y == label)[:cap].tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def macro_f1(y, predicted, labels):
    y, predicted = np.asarray(y), np.asarray(predicted)
    scores = []
    for label in labels:
        tp = np.sum((y == label) & (predicted == label))
        fp = np.sum((y != label) & (predicted == label))
        fn = np.sum((y == label) & (predicted != label))
        scores.append(0.0 if 2 * tp + fp + fn == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return float(np.mean(scores)), [float(s) for s in scores]


def balanced_accuracy(y, predicted, labels):
    """按类召回率的算术平均；样本少的类与样本多的类同权。"""
    y, predicted = np.asarray(y), np.asarray(predicted)
    recalls = []
    for label in labels:
        support = int(np.sum(y == label))
        if support == 0:
            continue
        recalls.append(float(np.sum((y == label) & (predicted == label))) / support)
    return float(np.mean(recalls)) if recalls else 0.0


def balanced_proxy(model, x, y, cap=100, drift_draws=8, gain_sigma=0.20, offset_sigma=0.30, seed=0):
    """A 线代理：按类 cap 的均衡子集 + 每特征增益/偏置漂移扰动。

    返回 clean 口径（macro_f1/balanced_accuracy/worst_class_f1）和漂移口径
    （drift_macro_f1_mean/p10/worst）。漂移扰动只用公开验证特征，不看标签，也不看隐藏集；
    它模拟 batch 3-10 的传感器增益/偏置变化，用来识别“公开集涨、跨 batch 退化”的候选。
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    index = balanced_indices(y, cap)
    xs, ys = x[index], y[index]
    labels = np.unique(y)
    predicted = np.asarray(model.predict(xs)).argmax(axis=1)
    score, per_class = macro_f1(ys, predicted, labels)
    recalls = balanced_accuracy(ys, predicted, labels)

    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    rng = np.random.default_rng(seed)
    drift = []
    for _ in range(int(drift_draws)):
        gain = 1.0 + gain_sigma * rng.standard_normal(x.shape[1])
        offset = offset_sigma * rng.standard_normal(x.shape[1]) * scale
        drift_predicted = np.asarray(model.predict(xs * gain + offset)).argmax(axis=1)
        drift.append(macro_f1(ys, drift_predicted, labels)[0])

    return {
        "macro_f1": score,
        "balanced_accuracy": recalls,
        "worst_class_f1": float(min(per_class)) if per_class else 0.0,
        "rows": int(len(index)),
        "per_class_f1": per_class,
        "drift_macro_f1_mean": float(np.mean(drift)) if drift else score,
        "drift_macro_f1_p10": float(np.percentile(drift, 10)) if drift else score,
        "drift_macro_f1_worst": float(min(drift)) if drift else score,
        "drift_draws": int(drift_draws),
        # 综合代理：clean 与漂移最差各占一半；单独要求 clean 涨或漂移不退化都会误杀。
        "proxy_score": 0.5 * score + 0.5 * (float(np.percentile(drift, 10)) if drift else score),
    }


def groups_from_ids(ids, pattern):
    keys = []
    for identity in ids:
        match = pattern.match(identity)
        if match is None:
            raise ValueError("sample id does not carry a group: %s" % identity)
        keys.append(match.group(1))
    return np.array(keys)


def group_worst_rmse(predict, x, y, groups):
    """C 线代理：公开验证集按发动机（unit）分组，返回最差发动机 RMSE 与 p90。"""
    predicted = np.asarray(predict(x), dtype=np.float64).reshape(-1)
    truth = np.asarray(y, dtype=np.float64)
    scores = []
    for group in np.unique(groups):
        mask = groups == group
        scores.append(float(np.sqrt(np.mean((predicted[mask] - truth[mask]) ** 2))))
    return {
        "mean_rmse": float(np.sqrt(np.mean((predicted - truth) ** 2))),
        "worst_group_rmse": float(max(scores)),
        "p90_group_rmse": float(np.percentile(scores, 90)),
        "groups": int(len(scores)),
        "group_metric": "unit",
    }


def fit_fresh(task, paths, classes, x, y, *, hidden, seed, learning_rate, batch_size, epochs, target_cap=None):
    """LOBO 折内从零训练的同结构小模型（不续训父检查点）。"""
    model = Model(task, paths, classes, x, y, hidden=hidden, seed=seed, learning_rate=learning_rate, batch_size=batch_size)
    if target_cap is not None:
        model.meta["target_cap"] = float(target_cap)
    model.fit(x, y, epochs)
    return model


def lobo_regression(x, y, groups, build, tail_k=TAIL_K):
    """build(train_x, train_y) -> 预测函数。返回逐轴承 RMSE 的均值/最差值与末段均值。"""
    x, y, groups = np.asarray(x), np.asarray(y), np.asarray(groups)
    per_group, tail = {}, {k: [] for k in tail_k}
    for name in sorted(set(groups.tolist())):
        held = groups == name
        predict = build(x[~held], y[~held])
        error = (np.asarray(predict(x[held])) - y[held]) ** 2
        per_group[name] = float(np.sqrt(error.mean()))
        for k in tail_k:
            tail[k].append(float(np.sqrt(error[:k].mean())))
    values = list(per_group.values())
    return {"mean_rmse": float(np.mean(values)), "worst_rmse": float(np.max(values)),
            "tail_mean_rmse": {str(k): float(np.mean(v)) for k, v in tail.items()}, "per_group_rmse": per_group}


def bearing_lobo(train, validation, *, hidden, seed, epochs, learning_rate, batch_size, target_cap=None):
    """B 线代理：公开 train+validation 的 12 个轴承做 LOBO，按给定配方从零训练折内模型。"""
    x = np.vstack([train["x"], validation["x"]])
    y = np.concatenate([train["y"], validation["y"]])
    groups = groups_from_ids(list(train["ids"]) + list(validation["ids"]), BEARING)

    def build(bx, by):
        model = fit_fresh("regression", train["paths"], [], bx, by, hidden=hidden, seed=seed, learning_rate=learning_rate,
                          batch_size=batch_size, epochs=epochs, target_cap=target_cap)
        return model.predict

    return lobo_regression(x, y, groups, build)


def unit_folds(ids, folds=5):
    """按发动机稳定分组（同一台发动机的所有循环同一折），不依赖行的先后顺序。"""
    units = groups_from_ids(ids, UNIT)
    names = sorted(set(units.tolist()))
    fold_of = {name: index % folds for index, name in enumerate(names)}
    return np.array([fold_of[u] for u in units]), fold_of
