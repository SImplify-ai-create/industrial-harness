from __future__ import annotations

import importlib.util
import json
import os
import urllib.error
import urllib.request
from typing import Any

from .budget import BudgetLedger
from .config import LLMConfig


class LLMClient:
    """模型调用客户端：OpenAI 兼容端点 / PyTRIO 官方千问，统一计量 Token。

    - mode=auto/openai：vLLM、本地 Qwen 等 OpenAI 兼容端点。
    - mode=pytrio：比赛唯一允许的 Qwen/Qwen3.8-27B，经 pytrio SDK 的 SamplingClient 调用。
    - mode=mock：离线自测，不联网。
    任何网络/解析失败都返回 None，由调用方降级到规则模式，保证闭环不中断。
    """

    def __init__(self, cfg: LLMConfig, ledger: BudgetLedger | None = None):
        self.cfg = cfg
        self.ledger = ledger
        self._broken = False
        self._calls = 0
        self._tokens = 0
        self._sampling: Any = None
        self._tokenizer: Any = None
        self.last_error: str = ""

    @property
    def available(self) -> bool:
        if self.cfg.mode == "off" or self._broken:
            return False
        if self.cfg.mode == "pytrio":
            return importlib.util.find_spec("pytrio") is not None
        return True

    def chat(self, system: str, user: str, max_tokens: int | None = None) -> str | None:
        if not self.available:
            return None
        if self.cfg.mode == "mock":
            return json.dumps(self._mock_payload(system), ensure_ascii=False)
        if self.cfg.mode == "pytrio":
            return self._chat_pytrio(system, user, max_tokens)

        payload = {
            "model": self.cfg.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
        }
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.cfg.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            self._broken = True
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None
        except Exception as exc:
            self._broken = True
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

        content = ""
        try:
            content = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError):
            self._broken = True
            self.last_error = "OpenAI 响应缺少 choices[0].message.content"
            return None

        usage = data.get("usage") or {}
        tokens = int(usage.get("total_tokens") or 0)
        if tokens <= 0:
            tokens = max(1, (len(system) + len(user) + len(content)) // 3)
        self._charge(tokens)
        return content

    def chat_json(self, system: str, user: str) -> dict[str, Any] | None:
        raw = self.chat(system, user)
        if raw is None:
            return None
        return _parse_json_block(raw)

    # ---------- PyTRIO 官方千问 ----------

    def _pytrio_client(self) -> Any:
        if self._sampling is not None:
            return self._sampling
        import pytrio as trio

        api_key = os.environ.get(self.cfg.pytrio_api_key_env) or self.cfg.api_key
        base_url = (self.cfg.pytrio_base_url or os.environ.get("PYTRIO_BASE_URL") or "").strip()
        if base_url:
            trio.configure(base_url=base_url, api_key=api_key or None)
        service = trio.ServiceClient(api_key=api_key or None)
        self._sampling = service.create_sampling_client(base_model=self.cfg.pytrio_model)
        return self._sampling

    def _pytrio_tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = self._pytrio_client().get_tokenizer()
        return self._tokenizer

    def _chat_pytrio(self, system: str, user: str, max_tokens: int | None) -> str | None:
        try:
            import pytrio as trio

            sampling = self._pytrio_client()
            tokenizer = self._pytrio_tokenizer()
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
            text = _apply_chat_template(tokenizer, messages, add_generation_prompt=True)
            ids = tokenizer.encode(text, add_special_tokens=False)
            response = sampling.sample(
                prompt=trio.ModelInput.from_ints(list(ids)),
                sampling_params=trio.SamplingParams(
                    max_tokens=max_tokens or self.cfg.max_tokens,
                    temperature=self.cfg.temperature,
                    seed=self.cfg.pytrio_seed,
                ),
                num_samples=1,
                return_text=True,
            ).result()
            content = (response.sequences[0].text or "") if response.sequences else ""
            tokens = int(getattr(response, "input_tokens", 0)) + int(getattr(response, "output_tokens", 0))
            self._charge(tokens or max(1, (len(system) + len(user) + len(content)) // 3))
            return content
        except Exception as exc:
            self._broken = True
            self.last_error = f"{type(exc).__name__}: {exc}"
            return None

    def _charge(self, tokens: int) -> None:
        self._calls += 1
        self._tokens += tokens
        if self.ledger is not None:
            self.ledger.charge(tokens=tokens, reason=f"llm:{self.cfg.mode}:{self.cfg.pytrio_model if self.cfg.mode == 'pytrio' else self.cfg.model}")

    def pytrio_status(self) -> dict[str, Any]:
        """给 doctor / CLI 用的 PyTRIO 可调用性快照（不发起网络请求）。"""
        key = os.environ.get(self.cfg.pytrio_api_key_env) or ""
        return {
            "mode": self.cfg.mode,
            "sdk": "installed" if importlib.util.find_spec("pytrio") is not None else "missing",
            "model": self.cfg.pytrio_model,
            "api_key_env": self.cfg.pytrio_api_key_env,
            "api_key": "set" if key else "missing",
            "base_url": self.cfg.pytrio_base_url or "https://pytrio.com (sdk default)",
            "available": self.available,
            "last_error": self.last_error,
        }

    @staticmethod
    def _mock_payload(system: str) -> dict[str, Any]:
        if "诊断" in system or "diagnos" in system.lower():
            return {
                "cause": "concept_drift",
                "confidence": 0.62,
                "evidence": ["mock: 特征漂移显著且历史性能下降"],
                "actions": ["retrain_recent", "recalibrate_threshold"],
            }
        return {"note": "mock", "advice": "keep_current_policy"}

    def stats(self) -> dict[str, int]:
        return {"calls": self._calls, "tokens": self._tokens}


def _apply_chat_template(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """Qwen 模板优先关闭思考块，老 tokenizer 不认参数时自动退回默认模板。"""
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )


def _parse_json_block(text: str) -> dict[str, Any] | None:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None
