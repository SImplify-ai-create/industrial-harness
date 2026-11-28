from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _filter_kwargs(cls, data: dict[str, Any]) -> dict[str, Any]:
    known = {f.name for f in fields(cls)}
    return {k: v for k, v in (data or {}).items() if k in known}


@dataclass
class LLMConfig:
    # auto: 配了 base_url 就连，连不上自动降级为规则模式
    mode: str = "auto"  # auto | openai | pytrio | mock | off
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key: str = "EMPTY"
    model: str = "qwen3-27b"
    temperature: float = 0.0
    max_tokens: int = 768
    timeout_s: int = 120
    # === PyTRIO 官方千问（比赛唯一允许调用的外部模型） ===
    pytrio_model: str = "Qwen/Qwen3.8-27B"
    pytrio_base_url: str = ""                       # 空 = SDK 默认 https://pytrio.com
    pytrio_api_key_env: str = "PYTRIO_API_KEY"      # 从环境变量读，不落盘
    pytrio_seed: int = 42


@dataclass
class BudgetConfig:
    max_gpu_minutes: float = 180.0
    max_tokens: int = 2_000_000
    max_annotations: int = 8000
    gpu_min_per_train_second: float = 1.0 / 60.0
    token_cost_weight: float = 1e-6
    annotation_cost_weight: float = 0.02
    # 老代账本口径（03 §2 + §3）：评估标签不记账；训练轮次在训练发生时扣（被拒也扣）
    eval_labels_free: bool = True


@dataclass
class DriftConfig:
    # 老代双路联合判据（G4 detectors.py + zhixun-engine/config.json）
    mmd_z_threshold: float = 3.0              # 结构路报警阈值
    ks_alpha: float = 0.05                     # 统一为老代 0.05（我们之前 0.01 统一过来）
    ks_effect_min: float = 0.1                 # KS 效应量下限，防大样本必显著
    tier_bounds: list[float] = field(default_factory=lambda: [1.0, 3.0])
    psi_top_k: int = 0                         # 高维筛选，默认关
    # 我们自己的漂移统计量，保留作旧路对照
    psi_warn: float = 0.10
    psi_crit: float = 0.25
    label_rate_warn: float = 0.05
    label_rate_crit: float = 0.12
    perf_drop_warn: float = 0.03
    perf_drop_crit: float = 0.08
    min_eval_samples: int = 100
    residual_factor: float = 3.0               # 残差报警倍数（老代 config.json）
    window_size: int = 600                     # 参考窗


@dataclass
class DataHealthConfig:
    """数据体检分档 —— 档位由数字定，LLM 只解释。老代 tool_layer_interface.md:62-76。"""
    degenerate_min_rows_per_fold: int = 25
    degenerate_min_positives: int = 2
    unpowered_decision_points: int = 650       # <650 点只跑模型层，FD001 60 批实测强行上策略变差 30%
    limited_decision_points: int = 2500        # 650-2500 策略层允许但只做方向性结论


@dataclass
class GateConfig:
    # 老代 8 道闸门（03 §2.3）
    accept_min: int = 30                       # G2 标注 ≥30
    accept_ratio: float = 0.2                  # 验收集比例
    min_gain: float = 0.03                     # G5 最小增益（老代 0.03；我们之前 0.003 调过来）
    static_margin: float = 0.05                # G6 静态锚：不劣于 baseline × (1 + 0.05)
    anti_forgetting_enabled: bool = False       # G8 抗遗忘默认关
    # G7 回滚保护：不劣于旧模型 20%
    rollback_patience: int = 2
    rollback_drop: float = 0.05
    # 配套参数
    max_regression: float = 0.01
    guard_max_drop: float = 0.10
    bootstrap_n: int = 200
    alpha: float = 0.05
    # 概念漂移弃旧 / 协变量漂移保留（03 §2）
    clean_keep_ratio_covariate: float = 0.7
    clean_keep_ratio_concept: float = 0.0
    # 稳定期抑制（APD，老代 config.json）
    apd_k: int = 8
    apd_max_suppress: int = 6
    apd_stable_z: float = 2.0
    # 软配额
    soft_quota_incremental_ratio: float = 0.6
    soft_quota_floor: int = 120


@dataclass
class EvolveConfig:
    # OpenEvolve 岛屿种群（策略层搜索后端）
    enabled: bool = True
    num_islands: int = 3
    bins: int = 5
    archive_size: int = 12
    exploration_ratio: float = 0.5
    exploitation_ratio: float = 0.3
    migration_interval: int = 4


@dataclass
class LessonConfig:
    # Kapso 经验库（教训 → 候选生成 → 门禁结算回写证据）
    enabled: bool = True
    harness_coord: str = "industrial"
    inject_top_k: int = 2


@dataclass
class IntegrationsConfig:
    # 第三方库：True 时尝试使用，装不上自动降级并在记录里标注
    cross_check_drift: bool = True
    evidently: bool = True
    nannyml: bool = True
    alibi: bool = True
    langfuse: bool = False
    inspect_eval: bool = False
    dvc: bool = False
    finetune: bool = False


@dataclass
class LoopConfig:
    cycles: int = 4
    candidates_per_cycle: int = 4
    max_train_seconds: int = 600
    seed: int = 7
    policy_every_n_cycles: int = 2
    policy_improve_eps: float = 0.01
    stream_batch_size: int = 800
    force_retrain_every: int = 3
    # 老代三臂适应强度（G4 train_mlp.py）
    arm_strength: dict[str, float] = field(default_factory=lambda: {"A": 1.0, "B": 0.5, "C": 0.0})
    # 悲观界系数（G4 train_round.py 默认 1.0）
    pessimism_k: float = 1.0


@dataclass
class Paths:
    root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    state_dir: Path = PROJECT_ROOT / "state"
    artifact_dir: Path = PROJECT_ROOT / "artifacts"
    registry_dir: Path = PROJECT_ROOT / "state" / "registry"
    record_path: Path = PROJECT_ROOT / "state" / "experiments.jsonl"
    budget_path: Path = PROJECT_ROOT / "state" / "budget.jsonl"
    policy_path: Path = PROJECT_ROOT / "state" / "policy.json"
    lessons_dir: Path = PROJECT_ROOT / "state" / "lessons"
    evolve_path: Path = PROJECT_ROOT / "state" / "evolve.json"
    tree_path: Path = PROJECT_ROOT / "state" / "solution_tree.json"
    reference_csv: Path = PROJECT_ROOT / "data" / "reference.csv"
    stream_glob: str = "stream_*.csv"


@dataclass
class Config:
    paths: Paths = field(default_factory=Paths)
    llm: LLMConfig = field(default_factory=LLMConfig)
    budget: BudgetConfig = field(default_factory=BudgetConfig)
    drift: DriftConfig = field(default_factory=DriftConfig)
    data_health: DataHealthConfig = field(default_factory=DataHealthConfig)
    gate: GateConfig = field(default_factory=GateConfig)
    loop: LoopConfig = field(default_factory=LoopConfig)
    evolve: EvolveConfig = field(default_factory=EvolveConfig)
    lessons: LessonConfig = field(default_factory=LessonConfig)
    integrations: IntegrationsConfig = field(default_factory=IntegrationsConfig)
    target: str = "label"
    id_column: str = "sample_id"
    positive_label: int = 1
    mlflow_enabled: bool = False
    mlflow_tracking_uri: str = "file:./state/mlruns"
    # 策略层只允许改这些键，闭环核心不可变 —— 受控 RSI 的硬边界
    policy_mutable: list[str] = field(
        default_factory=lambda: [
            "explore_ratio",
            "feature_frac",
            "recency_weight",
            "drift_sensitivity",
            "train_window",
            "prompt_style",
        ]
    )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["paths"] = {k: str(v) for k, v in d["paths"].items()}
        return d


def _deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def _default_dict() -> dict[str, Any]:
    return {
        "paths": {
            "root": str(PROJECT_ROOT),
            "data_dir": "data",
            "state_dir": "state",
            "artifact_dir": "artifacts",
            "registry_dir": "state/registry",
            "record_path": "state/experiments.jsonl",
            "budget_path": "state/budget.jsonl",
            "policy_path": "state/policy.json",
            "lessons_dir": "state/lessons",
            "evolve_path": "state/evolve.json",
            "tree_path": "state/solution_tree.json",
            "reference_csv": "data/reference.csv",
            "stream_glob": "stream_*.csv",
        },
        "llm": asdict(LLMConfig()),
        "budget": asdict(BudgetConfig()),
        "drift": asdict(DriftConfig()),
        "data_health": asdict(DataHealthConfig()),
        "gate": asdict(GateConfig()),
        "loop": asdict(LoopConfig()),
        "evolve": asdict(EvolveConfig()),
        "lessons": asdict(LessonConfig()),
        "integrations": asdict(IntegrationsConfig()),
        "target": "label",
        "id_column": "sample_id",
        "positive_label": 1,
        "mlflow_enabled": False,
        "mlflow_tracking_uri": "file:./state/mlruns",
        "policy_mutable": Config().policy_mutable,
    }


def load_config(path: str | Path | None = None) -> Config:
    raw = _default_dict()
    if path is None:
        default_yaml = PROJECT_ROOT / "config" / "default.yaml"
        path = default_yaml if default_yaml.exists() else None
    if path is not None and Path(path).exists():
        with open(path, "r", encoding="utf-8") as f:
            raw = _deep_update(raw, yaml.safe_load(f) or {})

    env_mode = os.environ.get("HARNESS_LLM_MODE")
    if env_mode:
        raw["llm"]["mode"] = env_mode

    root = Path(os.environ.get("HARNESS_ROOT", raw["paths"]["root"])).resolve()
    p = raw["paths"]
    paths = Paths(
        root=root,
        data_dir=(root / p["data_dir"]).resolve(),
        state_dir=(root / p["state_dir"]).resolve(),
        artifact_dir=(root / p["artifact_dir"]).resolve(),
        registry_dir=(root / p["registry_dir"]).resolve(),
        record_path=(root / p["record_path"]).resolve(),
        budget_path=(root / p["budget_path"]).resolve(),
        policy_path=(root / p["policy_path"]).resolve(),
        lessons_dir=(root / p["lessons_dir"]).resolve(),
        evolve_path=(root / p["evolve_path"]).resolve(),
        tree_path=(root / p["tree_path"]).resolve(),
        reference_csv=(root / p["reference_csv"]).resolve(),
        stream_glob=p["stream_glob"],
    )
    return Config(
        paths=paths,
        llm=LLMConfig(**_filter_kwargs(LLMConfig, raw.get("llm", {}))),
        budget=BudgetConfig(**_filter_kwargs(BudgetConfig, raw.get("budget", {}))),
        drift=DriftConfig(**_filter_kwargs(DriftConfig, raw.get("drift", {}))),
        data_health=DataHealthConfig(**_filter_kwargs(DataHealthConfig, raw.get("data_health", {}))),
        gate=GateConfig(**_filter_kwargs(GateConfig, raw.get("gate", {}))),
        loop=LoopConfig(**_filter_kwargs(LoopConfig, raw.get("loop", {}))),
        evolve=EvolveConfig(**_filter_kwargs(EvolveConfig, raw.get("evolve", {}))),
        lessons=LessonConfig(**_filter_kwargs(LessonConfig, raw.get("lessons", {}))),
        integrations=IntegrationsConfig(**_filter_kwargs(IntegrationsConfig, raw.get("integrations", {}))),
        target=raw.get("target", "label"),
        id_column=raw.get("id_column", "sample_id"),
        positive_label=int(raw.get("positive_label", 1)),
        mlflow_enabled=bool(raw.get("mlflow_enabled", False)),
        mlflow_tracking_uri=raw.get("mlflow_tracking_uri", "file:./state/mlruns"),
        policy_mutable=list(raw.get("policy_mutable", Config().policy_mutable)),
    )


def ensure_dirs(cfg: Config) -> None:
    for d in (
        cfg.paths.data_dir,
        cfg.paths.state_dir,
        cfg.paths.artifact_dir,
        cfg.paths.registry_dir,
    ):
        d.mkdir(parents=True, exist_ok=True)
