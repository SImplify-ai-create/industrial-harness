"""扩宽隐藏层并迁入旧检查点：旧权重与 Adam 状态原样保留，新增单元可训练。"""
import copy
import math
from pathlib import Path

import numpy as np

try:
    from .model import checkpoint_digest
except ImportError:
    from model import checkpoint_digest


def hidden_options(parent, widths=(32, 48, 64, 96, 128)):
    """可扩宽到的宽度：必须大于父模型，且参数量低于基线上限。"""
    inputs, output = len(parent.meta["paths"]), len(parent.meta["classes"]) or 1
    limit = (99999 - output) // (inputs + 1 + output)
    return [width for width in widths if parent.meta["hidden"] < width <= min(limit, 128)]


def epoch_cost(epochs, parent_hidden, hidden):
    """按宽度折算的 epoch 开销；扩宽后的矩阵乘法量约与隐藏宽度成正比。"""
    return epochs * hidden / float(parent_hidden)


def expand_hidden(parent, new_hidden, destination):
    """旧参数/Adam 嵌入新形状，新增单元可训练且扩宽后预测与父模型逐值一致。

    新增单元的 b1/w1 必须为零，才能让 h_new=tanh(0)=0，从而前向输出不变；
    但 w2 新增行必须非零，否则 dL/dh_new=0、新单元梯度永远为零（等效于没扩宽）。
    首步 w2 新增行乘 h_new=0 仍不改变输出，之后新单元即可获得梯度。
    """
    old_hidden = parent.meta["hidden"]
    if isinstance(new_hidden, bool) or not isinstance(new_hidden, int) or new_hidden not in hidden_options(parent):
        raise ValueError("new hidden width must exceed the parent and stay within the parameter budget")
    model = copy.deepcopy(parent)
    rng = np.random.default_rng([int(parent.meta["seed"]), int(new_hidden)])
    extra = new_hidden - old_hidden
    for group_name in ("params", "first", "second"):
        old_group = getattr(parent, group_name)
        new_group = {}
        for name, old in old_group.items():
            if name == "w1":
                value = np.zeros((old.shape[0], new_hidden), dtype=np.float64)
                value[:, :old_hidden] = old
            elif name == "b1":
                value = np.zeros(new_hidden, dtype=np.float64)
                value[:old_hidden] = old
            elif name == "w2":
                value = np.zeros((new_hidden, old.shape[1]), dtype=np.float64)
                value[:old_hidden, :] = old
                if group_name == "params":
                    value[old_hidden:, :] = rng.normal(0, math.sqrt(1 / new_hidden), (extra, old.shape[1]))
            else:
                value = old.copy()
            new_group[name] = value
        setattr(model, group_name, new_group)
    model.meta["hidden"] = new_hidden
    model.meta["parameter_count"] = sum(value.size for value in model.params.values())
    model.meta["hidden_parent"] = old_hidden
    model.meta["hidden_migration"] = "embed_old_init_new"
    model.validate()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    model.save(destination)
    return {"parent_hidden": old_hidden, "hidden": new_hidden, "method": "embed_old_init_new",
            "old_weights": "preserved", "new_units": "b1/w1 zero so output is unchanged, w2 random so trainable",
            "checkpoint_sha256": checkpoint_digest(destination)}
