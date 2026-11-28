# -*- coding: utf-8 -*-
"""G4 v7-run5 老代工具层 —— 纯 numpy，带 PROVENANCE。

来源：D:\\智能比赛\\2026-11-24\\v7-run5\\app\\{detectors,actions}.py
复制日期：2026-11-25
改动：
  - detectors.py / actions.py 原样复制，不改函数签名、不改内部逻辑；
  - train_mlp.py、train_stage.py、llm_cage.py 因与 harness 主循环耦合度高，
    暂不接入 —— 官方 baselines/ 子包已覆盖 train_mlp 的续训能力；
  - 边界规则（见 harness/manifest.py）：policy 层变异策略层时不能碰 g4/。

每个模块顶部都自带 PROVENANCE 注释，直接溯源老代文件。
"""

from . import detectors  # noqa: F401
from . import actions     # noqa: F401

__all__ = ["detectors", "actions"]
