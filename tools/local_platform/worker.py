# -*- coding: utf-8 -*-
"""Fake-platform round process with the one piece round_worker.FakeRnd omits: `rnd.frame.current_validation`.

The real platform hands the parent's public metric in the start frame; it is given to the agent as
`platform_parent_metric` and only recorded. It never gates the candidate (the agent's select decides).
"""
import argparse
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

RUNNER = Path(__file__).resolve().parent / "runner"
sys.path.insert(0, str(RUNNER))
import round_worker as rw  # noqa: E402
import score  # noqa: E402

BASE_URL = os.environ.get("PYTRIO_OPENAI_BASE_URL", "https://pytrio.com/api/openai/v1").rstrip("/")
MODEL = os.environ.get("CONTEST_MODEL", "Qwen/Qwen3.8-27B")


class GatewayReceipt:
    def __init__(self, text, call_id, model_name, response):
        self.text = text
        self.call_id = call_id
        self.response = response
        self.model_name = model_name


def _clean(text):
    text = (text or "").strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


class FramedRnd(rw.FakeRnd):
    def __init__(self, args):
        super().__init__(args)
        self.frame = {"current_validation": {"metrics": {score.PRIMARY[self.dataset_key]: args.parent_metric}}}
        self.model_name = MODEL
        self.model_calls = []

    def model(self, messages, **kwargs):
        if self.model_name == "stub":
            return super().model(messages, **kwargs)
        call_id = str(uuid.uuid4())
        self.call_ids.append(call_id)
        text, meta = self._chat(messages, kwargs)
        self.model_calls.append({"call_id": call_id, **meta})
        return GatewayReceipt(text, call_id, self.model_name, meta)

    def _chat(self, messages, kwargs):
        key = os.environ.get("PYTRIO_API_KEY")
        if not key:
            return "", {"source": "pytrio", "error": "PYTRIO_API_KEY not set"}
        max_tokens = int(kwargs.get("max_tokens") or 512)
        payload = {"model": self.model_name, "messages": messages,
                   "temperature": float(kwargs.get("temperature") or 0), "max_tokens": max_tokens,
                   # Qwen3.8-27B 默认会把 token 全花在 reasoning 上，content 为空；
                   # PyTRIO 的 OpenAI 兼容层支持顶层 enable_thinking=false。
                   "enable_thinking": False}
        last = ""
        for attempt in range(3):
            started = time.time()
            try:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                request = urllib.request.Request(
                    BASE_URL + "/chat/completions", data=body,
                    headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
                with urllib.request.urlopen(request, timeout=180) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                choice = (raw.get("choices") or [{}])[0]
                raw_text = (choice.get("message") or {}).get("content") or ""
                text = _clean(raw_text)
                meta = {"source": "pytrio", "model": self.model_name, "seconds": round(time.time() - started, 2),
                        "usage": raw.get("usage"), "finish_reason": choice.get("finish_reason"),
                        "response_sha256": hashlib.sha256((text or "").encode("utf-8")).hexdigest(),
                        # 原始回复正文随回执落盘（sha256 只能核对、不能复盘）
                        "text": text,
                        # 本地替身会剥掉 Markdown 代码围栏，官方平台不会：剥过就标出来，别让本地冒烟掩盖格式错误
                        "fenced": text != (raw_text or "").strip(),
                        # 发出去的消息序列：重问时应为 user → assistant（无效回复）→ user（纠正消息）
                        "message_roles": [message.get("role") for message in messages],
                        "last_user_message": messages[-1].get("content") if messages else None}
                if not text and choice.get("finish_reason") == "length" and payload["max_tokens"] < 2048:
                    payload["max_tokens"] = 2048
                    continue
                return text, meta
            except Exception as exc:  # noqa: BLE001 - 网关失败要显式记录；harness 侧没有回退，本轮直接报错失败
                last = "%s: %s" % (type(exc).__name__, exc)
                time.sleep(1.5 * (attempt + 1))
        return "", {"source": "pytrio", "model": self.model_name, "error": last}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", required=True, choices=list(rw.TASKS))
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--parent-metric", type=float, required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--public", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--app", required=True)
    ap.add_argument("--llm", default="stub", choices=("stub", "pytrio"))
    args = ap.parse_args()

    app_dir = Path(args.app).resolve()
    sys.path.insert(0, str(app_dir))
    score.set_app_dir(app_dir)
    import contest_submission  # noqa: E402 - must come after sys.path is set

    os.environ["CONTEST_APP_DIR"] = str(app_dir)
    os.environ["CONTEST_WORKSPACE"] = args.work
    os.environ["CONTEST_DATA_DIR"] = args.public
    os.makedirs(args.work, exist_ok=True)

    rnd = FramedRnd(args)
    error = None
    try:
        contest_submission.train(rnd)
    except BaseException as exc:  # noqa: BLE001 - failures are persisted, never swallowed
        import traceback
        traceback.print_exc()
        error = "%s: %s" % (type(exc).__name__, exc)

    record = rnd.record
    record["error"] = error
    record["llm_mode"] = args.llm
    record["model_calls"] = rnd.model_calls
    decision_file = Path(args.work) / "candidate" / "decision.json"
    if decision_file.exists():
        decision = json.loads(decision_file.read_text(encoding="utf-8"))
        record["decision"] = {k: decision.get(k) for k in ("decision_status", "decision", "model_reply_excerpt")}
    record["model_name"] = rnd.model_name
    record["model_calls"] = rnd.model_calls
    record["llm_mode"] = "stub" if rnd.model_name == "stub" else "pytrio"
    if rnd.submitted:
        record.update(rnd.submitted)
    Path(args.out).write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return 1 if error else 0


if __name__ == "__main__":
    sys.exit(main())
