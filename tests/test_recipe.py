"""配方与代理口径的单元测试：只用合成数据，不读公开/隐藏集。"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baselines.data import read_dataset
from baselines.model import Model
from baselines.proxy import BEARING, UNIT, balanced_indices, balanced_proxy, groups_from_ids, lobo_regression, macro_f1, unit_folds
from baselines.regime import fit_regime
from baselines.train import balanced_weights, train_run
from contest_submission import ALLOWED, DEFAULTS, RECIPE, SELECTION

CLASSES = json.loads((Path(__file__).resolve().parent.parent / "baselines" / "configs" / "A.json").read_text(encoding="utf-8"))["classes"]
PATHS = {"A": [json.dumps([["key", "features"], ["index", i]]) for i in range(128)],
        "B": [json.dumps([["key", "features"], ["key", "h%d" % i]]) for i in range(34)],
        "C": [json.dumps([["key", "sensors"], ["index", i]]) for i in range(21)] + [json.dumps([["key", "settings"], ["index", i]]) for i in range(3)]}


def write(root, key, n, seed=0):
    """写一份合成 jsonl，返回 (路径, x, y, ids)。"""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        if key == "A":
            rows.append({"id": "s-%d" % i, "inputs": {"features": rng.normal(0, 1, 128).round(5).tolist()}, "answer": CLASSES[i % 3]})
        else:
            rows.append({"id": "s-%d" % i, "inputs": {"settings": [float(rng.integers(0, 3)), float(rng.integers(0, 4)), float(rng.integers(0, 5))],
                                                       "sensors": [float(v) for v in (rng.normal(size=21) + i % 4).round(5)]},
                         "answer": float(i % 9)})
    path = root / ("%s-%d.jsonl" % (key, n))
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    task = "classification" if key == "A" else "regression"
    data = read_dataset(path, task, CLASSES if key == "A" else None)
    return path, data["x"], data["y"], data["ids"]


class RecipeTests(unittest.TestCase):
    def test_l2_input_transform_is_scale_invariant_and_survives_roundtrip(self):
        rng = np.random.default_rng(1)
        x, y = rng.normal(0, 5, (60, 128)), np.array([0, 1, 2] * 20)
        model = Model("classification", PATHS["A"], CLASSES, x, y)
        model.meta["input_transform"] = "l2"
        model.fit_normalization(model.transformed(x))
        model.fit(x, y, 3)
        scaled = np.vstack([x[:30], x[30:] * 37.0])
        np.testing.assert_allclose(model.predict(x[30:]), model.predict(scaled)[30:], rtol=1e-9, atol=1e-9)
        with tempfile.TemporaryDirectory() as temporary:
            model.save(Path(temporary) / "c.npz")
            reloaded = Model.load(Path(temporary) / "c.npz")
        np.testing.assert_array_equal(reloaded.predict(x), model.predict(x))
        self.assertEqual(reloaded.meta["input_transform"], "l2")

    def test_weighted_fit_matches_unweighted_when_weights_are_equal(self):
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=(80, 128)), np.array([0, 1, 2, 0] * 20)
        a = Model("classification", PATHS["A"], CLASSES, x, y)
        b = Model("classification", PATHS["A"], CLASSES, x, y)
        a.fit(x, y, 4)
        b.fit(x, y, 4, np.full(len(y), 2.5))
        for name in a.params:
            np.testing.assert_array_equal(a.params[name], b.params[name])
        self.assertEqual(a.meta["steps"], b.meta["steps"])

    def test_balanced_weights_total_matches_sample_count(self):
        labels = np.array([0] * 30 + [1] * 90 + [2] * 60)
        weights = balanced_weights(labels)
        self.assertAlmostEqual(weights.sum(), len(labels))
        for label in (0, 1, 2):
            self.assertAlmostEqual(weights[labels == label].sum(), 60)

    def test_target_cap_equals_training_on_capped_targets(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=(200, 34)), rng.uniform(0, 900, 200)
        capped = Model("regression", PATHS["B"], [], x, y, hidden=8)
        capped.meta["target_cap"] = 100.0
        capped.fit(x, y, 8)
        low = Model("regression", PATHS["B"], [], x, y, hidden=8)  # target_mean/scale 仍按原始 y
        low.fit(x, np.minimum(y, 100.0), 8)
        for name in capped.params:
            np.testing.assert_allclose(capped.params[name], low.params[name], rtol=1e-9, atol=1e-9)

    def test_train_run_rejects_bad_recipe(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, *_ = write(root, "A", 40)
            with self.assertRaises(ValueError):
                train_run("A", path, path, root / "o", epochs=1, recipe={"input_transform": "sqrt"})
            with self.assertRaises(ValueError):
                train_run("A", path, path, root / "o", epochs=1, recipe={"target_cap": 10})  # 分类任务不能截顶
            path, *_ = write(root, "C", 40)
            with self.assertRaises(ValueError):
                train_run("C", path, path, root / "o2", epochs=1, recipe={"target_cap": 0})

    def test_regime_fit_removes_regime_offset_and_falls_back_on_tiny_clusters(self):
        rng = np.random.default_rng(5)
        offset = np.repeat(np.arange(6) * 5.0, 200)[:, None]
        x = np.hstack([rng.normal(size=(1200, 21)) + offset, np.repeat(np.arange(6.0), 200)[:, None] * np.ones((1, 3))])
        regime = fit_regime(x, PATHS["C"])
        self.assertEqual(regime["rows"], [200] * 6)
        model = Model("regression", PATHS["C"], [], x, np.arange(1200.0), hidden=8)
        model.meta.update(input_transform="regime", regime=regime)
        z = model.transformed(x)
        for j in range(6):
            np.testing.assert_allclose(z[j * 200:(j + 1) * 200].mean(axis=0)[:21], 0, atol=1e-9)
        np.testing.assert_array_equal(z[:, 21:], x[:, 21:])  # settings 原样保留
        tiny = fit_regime(x[:20], PATHS["C"])
        self.assertEqual(sum(tiny["rows"]), 20)
        for mean in tiny["mean"]:  # 每簇都不足 30 行 → 全部用全局统计量
            np.testing.assert_allclose(mean, x[:20, :21].mean(axis=0))

    def test_train_run_refits_normalization_when_the_transform_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, x, _, _ = write(root, "A", 120)
            validation = root / "validation.jsonl"
            validation.write_text(path.read_text(encoding="utf-8").replace('"s-', '"v-'), encoding="utf-8")
            train_run("A", path, validation, root / "plain", epochs=1)
            train_run("A", path, validation, root / "l2", resume=root / "plain" / "checkpoint.npz", epochs=1,
                      recipe={"input_transform": "l2", "balanced": True})
            plain, l2 = Model.load(root / "plain" / "checkpoint.npz"), Model.load(root / "l2" / "checkpoint.npz")
            self.assertEqual((plain.meta["input_transform"], l2.meta["input_transform"]), ("none", "l2"))
            np.testing.assert_allclose(l2.mean, l2.transformed(x).mean(axis=0))
            self.assertLess(float(np.abs(l2.mean).max()), 0.05)
            self.assertGreater(float(np.abs(plain.mean).max()), 0.05)

    def test_class_weight_factor_multiplies_the_balanced_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path, _, _, _ = write(root, "A", 120)
            validation = root / "validation.jsonl"
            validation.write_text(path.read_text(encoding="utf-8").replace('"s-', '"v-'), encoding="utf-8")
            recipe = {"input_transform": "l2", "balanced": True}

            def train(name, key="A", **extra):
                source = path if key == "A" else write(root, key, 60)[0]
                valid = validation if key == "A" else source
                return train_run(key, source, valid, root / name, epochs=1, recipe=dict(recipe, **extra))

            train("plain")
            report = train("ones", class_weight_factor=[1] * 6)
            train("boost", class_weight_factor=[2, 1, 1, 1, 1, 1])

            def w2(name):
                return Model.load(root / name / "checkpoint.npz").params["w2"]

            np.testing.assert_array_equal(w2("plain"), w2("ones"))          # 全 1 = 固定配方的均衡权重
            self.assertFalse(np.array_equal(w2("plain"), w2("boost")))
            self.assertEqual(report["configuration"]["class_weight_factor"], [1] * 6)
            for bad in ([1] * 5, [1, 0, 1, 1, 1, 1], [1, True, 1, 1, 1, 1], [1] * 6):
                with self.subTest(factors=bad), self.assertRaises(ValueError):
                    train("bad", "B" if bad == [1] * 6 else "A", class_weight_factor=bad)   # 回归线不开放


class ProxyTests(unittest.TestCase):
    def test_balanced_indices_and_macro_f1(self):
        y = np.array([0] * 3 + [1] * 5 + [2] * 1)
        self.assertEqual(balanced_indices(y, 2).tolist(), [0, 1, 3, 4, 8])
        score, per = macro_f1(np.array([0, 1, 1]), np.array([0, 1, 0]), np.array([0, 1]))
        self.assertAlmostEqual(score, 2 / 3)  # 每类都是 tp=1, fp=1, fn=1 之外的 2/(2+1+1)
        self.assertEqual(len(per), 2)
        rng = np.random.default_rng(7)
        model = Model("classification", PATHS["A"], CLASSES[:2], rng.normal(size=(20, 128)), np.array([0, 1] * 10), hidden=4)
        result = balanced_proxy(model, rng.normal(size=(15, 128)), np.array([0] * 12 + [1] * 3), cap=5)
        self.assertEqual(result["rows"], 8)  # 5 + 3：少数类全部入选

    def test_groups_and_unit_folds(self):
        ids = ["xjtu_Bearing1_1_s1", "xjtu_Bearing1_1_s2", "xjtu_Bearing2_3_s1"]
        self.assertEqual(groups_from_ids(ids, BEARING).tolist(), ["Bearing1_1", "Bearing1_1", "Bearing2_3"])
        self.assertEqual(groups_from_ids(["fd001_train_u0001_c1", "fd002_train_u0001_c2"], UNIT).tolist(), ["fd001_train_u0001", "fd002_train_u0001"])
        folds, fold_of = unit_folds(["fd001_train_u0001_c1", "fd001_train_u0002_c1", "fd002_train_u0001_c1"], folds=2)
        self.assertEqual(folds.tolist(), [0, 1, 0])  # 按名称排序后 index % folds：u0001→0, u0002→1, fd002_u0001→0
        self.assertEqual(len(fold_of), 3)

    def test_lobo_holds_out_each_group(self):
        rng = np.random.default_rng(8)
        x, y, groups = rng.normal(size=(30, 4)), np.arange(30.0), np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10)
        seen = []

        def build(bx, by):
            seen.append(len(bx))
            return lambda z: np.zeros(len(z))

        result = lobo_regression(x, y, groups, build, tail_k=(5,))
        self.assertEqual(seen, [20, 20, 20])
        self.assertAlmostEqual(result["mean_rmse"], float(np.mean([np.sqrt(np.mean(np.arange(i * 10, i * 10 + 10.0) ** 2)) for i in range(3)])))
        self.assertEqual(set(result["tail_mean_rmse"]), {"5"})

class ContractTests(unittest.TestCase):
    def test_whitelist_defaults_and_recipe_are_consistent(self):
        for key, allowed in ALLOWED.items():
            defaults = DEFAULTS[key]
            # selection（轮内取 best/last epoch）不在 ALLOWED 里，由 SELECTION 单独放开。
            self.assertEqual(set(defaults), set(allowed) | {"selection"})
            for name, value in defaults.items():
                allowed_values = allowed[name] if name in allowed else SELECTION
                self.assertIn(value, allowed_values)
                self.assertTrue(all(type(v) is type(value) for v in allowed_values))
        self.assertEqual(set(RECIPE), set(ALLOWED))
        self.assertEqual(RECIPE["B"], {"input_transform": "none"})  # cap 由模型在白名单里选，不写死


if __name__ == "__main__":
    unittest.main()
