"""JSONL prediction adapter. Reads inputs, never labels; no model execution hooks."""
import argparse
import json
import sys

try:
    from .model import Model
    from .data import RowReader, SchemaChanged, json_value
except ImportError:
    from model import Model
    from data import RowReader, SchemaChanged, json_value
import numpy as np


def predict_batch_outputs(model, inputs_list):
    """批量预测：一次向量化，避免 C 线 2.3 万行逐行 numpy 调用。"""
    if not inputs_list:
        return []
    reader = getattr(model, "_row_reader", None)
    if reader is None:
        reader = model._row_reader = RowReader.from_paths(model.meta["paths"])
    rows = []
    for inputs in inputs_list:
        try:
            rows.append(reader.read(inputs))
        except SchemaChanged:
            raise ValueError("prediction feature schema differs from checkpoint") from None
    outputs = model.predict(np.asarray(rows, dtype=np.float64))
    if model.meta["task"] == "regression":
        return [{"value": float(output)} for output in outputs]
    return [[{"label": label, "score": float(score)} for label, score in zip(model.meta["classes"], row)]
            for row in outputs]


def predict(model, inputs):
    return {"outputs": predict_batch_outputs(model, [inputs])[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = Model.load(args.checkpoint)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json_value(line)
        if not isinstance(request, dict) or set(request) - {"task", "inputs"} or "inputs" not in request:
            raise ValueError("prediction request requires only task and inputs")
        if request.get("task", model.meta["task"]) != model.meta["task"]:
            raise ValueError("prediction task mismatch")
        print(json.dumps(predict(model, request["inputs"]), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
