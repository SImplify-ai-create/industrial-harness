from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


def _flatten(d: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        elif isinstance(v, (int, float, bool, str)):
            out[key] = v
    return out


class RecordStore:
    """实验记录：始终写本地 jsonl（评测断网也能留痕），可选同步 MLflow。"""

    def __init__(
        self,
        path: Path,
        mlflow_enabled: bool = False,
        mlflow_tracking_uri: str = "file:./state/mlruns",
    ):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.mlflow = None
        if mlflow_enabled:
            try:
                import mlflow  # type: ignore

                mlflow.set_tracking_uri(mlflow_tracking_uri)
                mlflow.set_experiment("industrial-self-evolution")
                self.mlflow = mlflow
            except Exception:
                self.mlflow = None

    def log(self, **fields: Any) -> dict[str, Any]:
        rec = {
            "run_id": fields.pop("run_id", uuid.uuid4().hex[:12]),
            "ts": time.time(),
            "iso_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        rec.update(fields)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        self._log_mlflow(rec)
        return rec

    def _log_mlflow(self, rec: dict[str, Any]) -> None:
        if self.mlflow is None:
            return
        try:
            with self.mlflow.start_run(run_name=f"c{rec.get('cycle')}-{rec.get('stage')}-{rec['run_id']}"):
                self.mlflow.log_params(_flatten({
                    "config": rec.get("config") or {},
                    "policy": rec.get("policy") or {},
                }))
                metrics = {
                    k: float(v)
                    for k, v in _flatten({"metrics": rec.get("metrics") or {}}).items()
                }
                if metrics:
                    self.mlflow.log_metrics(metrics)
                self.mlflow.set_tags({
                    "stage": str(rec.get("stage")),
                    "decision": str(rec.get("decision")),
                    "cycle": str(rec.get("cycle")),
                })
        except Exception:
            # 记录失败不允许影响主闭环
            pass

    def load(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    def stage(self, name: str) -> list[dict[str, Any]]:
        return [r for r in self.load() if r.get("stage") == name]

    def summary(self) -> dict[str, Any]:
        rows = self.load()
        counts: dict[str, int] = {}
        for r in rows:
            counts[str(r.get("stage"))] = counts.get(str(r.get("stage")), 0) + 1
        decisions: dict[str, int] = {}
        for r in rows:
            d = str(r.get("decision") or "-")
            decisions[d] = decisions.get(d, 0) + 1
        return {"total": len(rows), "by_stage": counts, "by_decision": decisions}
