"""知识层账本：爬取、入库、经验抽取、离线问答的每一次动作都留痕。"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class KnowledgeLedger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, action: str, **fields: Any) -> dict[str, Any]:
        entry = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "action": action, **fields}
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        return entry

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        rows = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return rows

    def extracted(self) -> dict[str, str]:
        """已抽取过经验卡的 source_id -> sha256，避免重复花 token。"""
        done: dict[str, str] = {}
        for row in self.entries():
            if row.get("action") == "extract" and row.get("status") == "ok":
                done[str(row.get("source"))] = str(row.get("sha256") or "")
        return done

    def summary(self) -> dict[str, Any]:
        rows = self.entries()
        counts: dict[str, int] = {}
        for row in rows:
            counts[row.get("action", "?")] = counts.get(row.get("action", "?"), 0) + 1
        return {
            "path": str(self.path),
            "entries": len(rows),
            "by_action": counts,
            "bytes": sum(int(r.get("bytes") or 0) for r in rows),
            "chars": sum(int(r.get("chars") or 0) for r in rows),
            "tokens": sum(int(r.get("tokens") or 0) for r in rows),
            "last": rows[-1] if rows else None,
        }
