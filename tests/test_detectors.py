"""19 条漂移检测器的离线契约测试：不联网、不落盘。"""
from __future__ import annotations

import numpy as np
import pytest

from harness import detectors
from harness.detectors.registry import ALARM_ONLY_IDS, ENABLED_IDS, REGISTRY


def _matrices(n=200, d=8, seed=0):
    rng = np.random.RandomState(seed)
    return rng.normal(size=(n, d)), rng.normal(size=(n, d))


def test_registry_counts():
    assert len(REGISTRY) == 19
    assert len(ENABLED_IDS) == 3
    assert len(ALARM_ONLY_IDS) == 1


def test_run_reports_every_detector_with_core_fields():
    train, val = _matrices()
    detectors.reset_default_registry()
    report = detectors.run(train, val, stage="train", labels_train=None, labels_val=None)

    assert report["stage"] == "train"
    assert report["counts"]["total"] == 19
    assert set(report["detectors"]) == set(REGISTRY)
    for det_id, entry in report["detectors"].items():
        assert entry["id"] == det_id
        assert entry["status"] in detectors.STATUSES
        assert isinstance(entry["available"], bool)

    # 3 条默认开的检测器在纯特征输入下必须出数
    assert isinstance(report["detectors"]["bbsd"]["value"], float)
    assert isinstance(report["detectors"]["mahal_pen"]["value"], float)
    # 缺 probs 的 argmax_kl 必须原样标 unavailable，不能伪造数值
    assert report["detectors"]["argmax_kl"]["available"] is False
    assert report["detectors"]["argmax_kl"]["value"] is None


def test_predict_stage_is_rejected():
    train, val = _matrices(n=40, d=4)
    with pytest.raises(detectors.StageNotAllowed):
        detectors.run(train, val, stage="predict")
