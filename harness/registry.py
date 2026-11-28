from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any


class ModelRegistry:
    """版本化模型注册表：不可变版本 + champion/previous 别名，回滚即切别名。

    默认本地实现；若开启 MLflow 则额外同步一份到 Model Registry。
    """

    def __init__(self, root: Path, mlflow_enabled: bool = False, tracking_uri: str = ""):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.versions_dir = self.root / "versions"
        self.versions_dir.mkdir(parents=True, exist_ok=True)
        self.aliases_path = self.root / "aliases.json"
        self.mlflow = None
        if mlflow_enabled:
            try:
                import mlflow  # type: ignore

                mlflow.set_tracking_uri(tracking_uri or "file:./state/mlruns")
                self.mlflow = mlflow
            except Exception:
                self.mlflow = None

    def _load(self) -> dict[str, Any]:
        if not self.aliases_path.exists():
            return {"next_version": 1, "champion": None, "previous": None, "history": []}
        with open(self.aliases_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _save(self, state: dict[str, Any]) -> None:
        tmp = self.aliases_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        tmp.replace(self.aliases_path)

    def register(
        self,
        artifact_dir: Path,
        metrics: dict[str, Any],
        config: dict[str, Any],
        cycle: int,
        notes: str = "",
        extra: dict[str, Any] | None = None,
    ) -> str:
        state = self._load()
        n = int(state["next_version"])
        version = f"v{n:04d}"
        vdir = self.versions_dir / version
        vdir.mkdir(parents=True, exist_ok=True)
        for name in ("model.joblib", "metrics.json", "config.json"):
            src = Path(artifact_dir) / name
            if src.exists():
                shutil.copy2(src, vdir / name)
        meta = {
            "version": version,
            "cycle": cycle,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "metrics": metrics,
            "config": config,
            "source_dir": str(artifact_dir),
            "notes": notes,
            "extra": extra or {},
        }
        with open(vdir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        state["next_version"] = n + 1
        state["history"].append({"action": "register", "version": version, "cycle": cycle, "ts": time.time()})
        self._save(state)
        self._mlflow_register(artifact_dir, version, metrics, config)
        return version

    def promote(self, version: str, cycle: int, reason: str = "") -> None:
        state = self._load()
        state["previous"] = state.get("champion")
        state["champion"] = version
        state["history"].append(
            {"action": "promote", "version": version, "previous": state["previous"], "cycle": cycle, "reason": reason, "ts": time.time()}
        )
        self._save(state)
        self._mlflow_alias(version, "champion")

    def rollback(self, cycle: int, reason: str = "") -> str | None:
        """切 alias 回上一版本。硬门禁：上一版 artifact 必须存在。

        这是工业模型回滚的唯一合法路径 —— 绝对不能"重新训练一遍"当回滚。
        重新训练 = 烧新一轮 GPU/LLM 预算 + 随机性导致回来的模型不是原来那个 + 浪费预算窗口。
        """
        state = self._load()
        prev = state.get("previous")
        if not prev:
            return None
        # ===== 硬门禁检查：上一版 artifact 必须完整存在 =====
        prev_dir = self.versions_dir / prev
        if not prev_dir.exists() or not (prev_dir / "model.joblib").exists():
            # 上一版 artifact 被删了 —— 这种情况下"重新训练当回滚"是违规的，直接报错
            raise RuntimeError(
                f"无法回滚到 {prev}：artifact 目录不存在或不完整。"
                f"这是离线环境，不能重新训练当回滚。请先恢复上一版 artifact。"
            )
        old_champion = state.get("champion")
        state["champion"] = prev
        state["previous"] = old_champion
        state["history"].append(
            {"action": "rollback", "from": old_champion, "to": prev, "cycle": cycle, "reason": reason, "ts": time.time()}
        )
        self._save(state)
        self._mlflow_alias(prev, "champion")
        # MLflow 不可用时，本地 JSON registry 就是 alias 的唯一真相源 —— 回滚已生效
        return prev

    def champion(self) -> str | None:
        return self._load().get("champion")

    def previous(self) -> str | None:
        return self._load().get("previous")

    def meta(self, version: str) -> dict[str, Any] | None:
        p = self.versions_dir / version / "meta.json"
        if not p.exists():
            return None
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    def model_dir(self, version: str) -> Path:
        return self.versions_dir / version

    def status(self) -> dict[str, Any]:
        state = self._load()
        champ = state.get("champion")
        return {
            "champion": champ,
            "previous": state.get("previous"),
            "champion_meta": self.meta(champ) if champ else None,
            "n_versions": int(state.get("next_version", 1)) - 1,
            "recent_history": state.get("history", [])[-6:],
        }

    def _mlflow_register(self, artifact_dir: Path, version: str, metrics: dict, config: dict) -> None:
        if self.mlflow is None:
            return
        try:
            model_path = Path(artifact_dir) / "model.joblib"
            if model_path.exists():
                self.mlflow.log_artifact(str(model_path), artifact_path="model")
            self.mlflow.log_dict({"metrics": metrics, "config": config}, "meta.json")
        except Exception:
            pass

    def _mlflow_alias(self, version: str, alias: str) -> None:
        if self.mlflow is None:
            return
        try:
            from mlflow import MlflowClient  # type: ignore

            client = MlflowClient()
            client.set_registered_model_alias("industrial_model", alias, version)
        except Exception:
            pass
