"""Read only explicitly supplied public training/validation JSONL."""
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}
MAX_FEATURES = 4096
CACHE_FORMAT = "data-cache-v1"


def sha256(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    # dict() 在 C 层构造并保留首个键的位置；键数变少即说明出现重复键。
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON key")
    return result


def _reject_constant(_):
    raise ValueError("nonfinite JSON number")


_DECODER = json.JSONDecoder(object_pairs_hook=unique_object, parse_constant=_reject_constant)


def json_value(raw):
    # 复用同一个 decoder，避免每行都构造 JSONDecoder；语义与 json.loads 完全一致。
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    return _DECODER.decode(raw)


def _key_allowed(key):
    return isinstance(key, str) and re.sub(r"[^a-z0-9]", "", key.lower()) not in FORBIDDEN_INPUTS


def _numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _leaf(value):
    if _numeric(value):
        return float(value)
    raise ValueError("model inputs must contain finite numeric features only")


def _traverse(inputs):
    """Validate one row and return (paths, schema tree). This is the reference semantics."""
    pairs = []
    tree = _visit(inputs, [], 0, pairs)
    if not pairs or len(pairs) > MAX_FEATURES:
        raise ValueError("expected 1..4096 numeric features")
    return [path for path, _ in pairs], [value for _, value in pairs], tree


def _visit(value, path, depth, pairs):
    if depth > 16:
        raise ValueError("input nesting exceeds limit")
    if isinstance(value, dict):
        children = []
        for key in sorted(value):
            if not _key_allowed(key):
                raise ValueError("target-derived input field is not allowed")
            children.append((key, _visit(value[key], path + [("key", key)], depth + 1, pairs)))
        return ("key", children)
    if isinstance(value, list):
        return ("list", [_visit(child, path + [("index", index)], depth + 1, pairs) for index, child in enumerate(value)])
    pairs.append((json.dumps(path, ensure_ascii=False, separators=(",", ":")), _leaf(value)))
    return ("leaf", None)


def flatten(inputs):
    """Flatten one input row into (paths, values); the reference implementation."""
    paths, values, _ = _traverse(inputs)
    return paths, values


class SchemaChanged(Exception):
    """A row does not follow the compiled schema."""


_SchemaChanged = SchemaChanged


def _structure_from_paths(paths):
    """Rebuild a placeholder input tree whose traversal reproduces exactly `paths`."""
    parsed = []
    for path in paths:
        steps = json.loads(path) if isinstance(path, str) else None
        if not isinstance(steps, list) or not steps or any(
                not isinstance(step, list) or len(step) != 2 or step[0] not in ("key", "index") for step in steps):
            raise ValueError("invalid feature schema")
        parsed.append(steps)
    root = [] if parsed[0][0][0] == "index" else {}
    for steps in parsed:
        container, last = root, len(steps) - 1
        for position, step in enumerate(steps):
            kind, key = step
            leaf = position == last
            if kind == "index":
                if not isinstance(container, list) or type(key) is not int or key < 0:
                    raise ValueError("invalid feature schema")
                while len(container) <= key:
                    container.append(None)
                child = container[key]
            elif kind == "key":
                if not isinstance(container, dict) or not isinstance(key, str):
                    raise ValueError("invalid feature schema")
                child = container.get(key)
            else:
                raise ValueError("invalid feature schema")
            if child is None:
                child = 0.0 if leaf else ([] if steps[position + 1][0] == "index" else {})
                container[key] = child
            elif leaf or type(child) is not (list if steps[position + 1][0] == "index" else dict):
                raise ValueError("invalid feature schema")
            container = child
    return root


def _compile(tree):
    """Generate a straight-line extractor for one validated schema tree.

    The extractor returns the value list directly: leaves are collected by name and emitted as a single
    list literal, so the hot path avoids one Python-level `list.append` call per feature.
    """
    lines, env = ["def extract(v):"], {"_leaf": _leaf, "_S": _SchemaChanged}
    count = [0]
    collected = []

    def name():
        count[0] += 1
        return "a%d" % count[0]

    def emit(node, expr):
        kind, children = node
        current = name()
        lines.append("    %s = %s" % (current, expr))
        if kind == "leaf":
            lines.append("    if %s.__class__ is not float: %s = _leaf(%s)" % (current, current, current))
            collected.append(current)
        elif kind == "key":
            constant = "k%d" % len(env)
            env[constant] = frozenset(key for key, _ in children)
            lines.append("    if %s.__class__ is not dict or %s.keys() != %s: raise _S" % (current, current, constant))
            for key, child in children:
                emit(child, "%s[%r]" % (current, key))
        else:
            lines.append("    if %s.__class__ is not list or len(%s) != %d: raise _S" % (current, current, len(children)))
            if children and all(child[0] == "leaf" for child in children):
                # 同构数值数组：仍走 for 循环，但先攒进局部列表，最后整体解包进返回值。
                bucket, item = name(), name()
                lines.append("    %s = []" % bucket)
                lines.append("    for %s in %s:" % (item, current))
                lines.append("        if %s.__class__ is not float: %s = _leaf(%s)" % (item, item, item))
                lines.append("        %s.append(%s)" % (bucket, item))
                collected.append("*" + bucket)
            else:
                for index, child in enumerate(children):
                    emit(child, "%s[%d]" % (current, index))

    emit(tree, "v")
    lines.append("    return [%s]" % ", ".join(collected))
    namespace = {}
    exec(compile("\n".join(lines), "<feature-extractor>", "exec"), env, namespace)
    return namespace["extract"]


class RowReader:
    """Schema-compiled feature extractor with the exact accept/reject semantics of `flatten`.

    The compiled fast path handles rows that follow the schema; anything it rejects falls back to the
    reference traversal, so exotic-but-valid rows are still accepted and invalid rows raise the same errors.
    """

    __slots__ = ("paths", "_extract")

    def __init__(self, paths, extract):
        self.paths, self._extract = list(paths), extract

    @classmethod
    def from_inputs(cls, inputs):
        paths, _, tree = _traverse(inputs)
        return cls(paths, _compile(tree))

    @classmethod
    def from_paths(cls, paths):
        """Compile from canonical path strings, e.g. a checkpoint's `paths`."""
        if not isinstance(paths, list) or not 1 <= len(paths) <= MAX_FEATURES:
            raise ValueError("invalid feature schema")
        canonical, _, tree = _traverse(_structure_from_paths(paths))
        if canonical != paths:
            raise ValueError("invalid feature schema")
        return cls(canonical, _compile(tree))

    def read(self, inputs):
        """Return the feature values; raises _SchemaChanged when the row does not match `self.paths`."""
        try:
            return self._extract(inputs)
        except _SchemaChanged:
            row_paths, values = flatten(inputs)
            if row_paths != self.paths:
                raise
            return values


def _read_cache(cache_path, task, expected_paths):
    """读回一份缓存；结构可疑、损坏或与 expected_paths 不匹配时返回 None（回退解析）。"""
    try:
        with np.load(cache_path, allow_pickle=False) as arrays:
            x, y, meta = arrays["x"], arrays["y"], str(arrays["meta"])
        info = json.loads(meta)
        ids, paths = info["ids"], info["paths"]
        if x.dtype != np.float64 or x.ndim != 2 or y.shape != (x.shape[0],) or len(ids) != x.shape[0] \
                or len(paths) != x.shape[1] or info.get("format") != CACHE_FORMAT:
            return None
        expected = np.int64 if task == "classification" else np.float64
        if y.dtype != expected:
            return None
        if expected_paths is not None and list(paths) != list(expected_paths):
            return None
        return {"ids": list(ids), "x": x, "y": y, "paths": list(paths), "sha256": info["sha256"]}
    except Exception:
        return None


def _write_cache(cache_path, result):
    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_name("%s.%d.tmp" % (cache_path.stem, os.getpid()))
        np.savez(temporary, x=result["x"], y=result["y"],
                meta=np.array(json.dumps({"format": CACHE_FORMAT, "ids": result["ids"],
                                          "paths": result["paths"], "sha256": result["sha256"]})))
        os.replace(str(temporary) + ".npz", str(cache_path))
    except OSError:
        pass  # 缓存写失败只损失提速，不影响正确性


def read_dataset(path, task, classes=None, expected_paths=None, cache_dir=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    raw = path.read_bytes()
    # 可选的落盘缓存：键 = 缓存格式 + task/classes 指纹 + 数据文件内容指纹。缓存只存解析后的矩阵，
    # 读回与逐行解析逐位一致；任何损坏或不匹配都静默回退到解析路径，行为与不启用时完全相同。
    cache_path = None
    if cache_dir is not None:
        label = task if not classes else "%s-%s" % (task, hashlib.sha256(json.dumps(classes).encode("utf-8")).hexdigest()[:12])
        cache_path = Path(cache_dir) / ("%s-%s-%s.npz" % (CACHE_FORMAT, label, sha256(raw).split(":", 1)[1]))
        hit = _read_cache(cache_path, task, expected_paths)
        if hit is not None:
            return hit
    ids, features, targets = [], [], []
    seen = set()
    reader = None if expected_paths is None else RowReader.from_paths(expected_paths)
    paths = expected_paths
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json_value(line)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
            raise ValueError(f"line {number}: id, inputs and answer are required")
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
        if reader is None:
            reader = RowReader.from_inputs(row["inputs"])
            paths = reader.paths
        try:
            values = reader.read(row["inputs"])
        except _SchemaChanged:
            raise ValueError(f"line {number}: feature schema changed") from None
        answer = row["answer"]
        if task == "classification":
            if not isinstance(answer, str) or not classes or answer not in classes:
                raise ValueError(f"line {number}: label is outside the configured class list")
            target = classes.index(answer)
        elif task == "regression":
            if isinstance(answer, bool) or not isinstance(answer, (float, int)) or not math.isfinite(answer) or answer < 0:
                raise ValueError(f"line {number}: RUL must be a finite nonnegative number")
            target = float(answer)
        else:
            raise ValueError("unsupported task")
        ids.append(identity); seen.add(identity); features.append(values); targets.append(target)
    if not ids:
        raise ValueError("dataset is empty")
    result = {"ids": ids, "x": np.asarray(features, dtype=np.float64),
              "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
              "paths": paths, "sha256": sha256(raw)}
    if cache_path is not None:
        _write_cache(cache_path, result)
    return result
