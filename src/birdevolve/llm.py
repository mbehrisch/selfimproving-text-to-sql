"""Minimal client for an OpenAI-compatible chat endpoint such as vLLM."""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request


class InfraError(RuntimeError):
    """The model server or agent process failed; says nothing about the SQL."""


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY",
                 temperature: float | None = None, max_tokens: int = 16384, timeout: float = 600):
        self.base_url = base_url.rstrip("/")
        self.model, self.api_key = model, api_key
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        # The endpoint is local to the job; never route it through a cluster proxy.
        local = re.match(r"https?://(127\.0\.0\.1|localhost)[:/]", self.base_url)
        self._opener = urllib.request.build_opener(
            *([urllib.request.ProxyHandler({})] if local else []))

    def chat(self, messages: list[dict]) -> tuple[str, dict]:
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload).encode()
        for attempt in range(4):
            request = urllib.request.Request(
                f"{self.base_url}/chat/completions", body,
                {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
            try:
                with self._opener.open(request, timeout=self.timeout) as response:
                    data = json.load(response)
                text = data["choices"][0]["message"].get("content") or ""
                return strip_thinking(text), data.get("usage") or {}
            except urllib.error.HTTPError as exc:
                error = f"HTTP {exc.code}: {exc.read()[:500].decode('utf-8', 'replace')}"
                if exc.code < 500 and exc.code != 429:
                    raise InfraError(error) from exc
            except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError) as exc:
                error = repr(exc)
            if attempt < 3:
                time.sleep(2 ** attempt)
        raise InfraError(error)


def strip_thinking(text: str) -> str:
    return text.rsplit("</think>", 1)[-1].strip()


def extract_sql(text: str) -> str:
    """The last fenced block, or the text itself when it starts like a query."""
    text = strip_thinking(text)
    blocks = re.findall(r"```(?:sqlite|sql)?\s*\n?(.*?)```", text, re.S | re.I)
    candidates = [b.strip() for b in blocks if re.match(r"\s*(--|/\*|\(|select\b|with\b)", b, re.I)]
    if candidates:
        return candidates[-1]
    return text if re.match(r"(select|with)\b", text, re.I) else ""
