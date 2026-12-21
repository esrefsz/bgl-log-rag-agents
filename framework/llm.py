"""LLM clients.

* OpenAICompatClient : any OpenAI-compatible /chat/completions endpoint (vLLM, TGI,
  institutional servers, OpenAI, OpenRouter, ...). Only depends on `requests`.
  Retry policy: unlimited back-off on 429, limited retries on 408 / client timeout.
* MockClient         : deterministic offline stand-in used for end-to-end tests of the
  pipeline (no network). It is NOT a baseline.

All clients return a normalised message:
  {"content": str, "tool_calls": [{"id": str, "name": str, "arguments": dict}],
   "usage": {"prompt_tokens": int, "completion_tokens": int}}
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import warnings
from typing import Any

import requests

warnings.filterwarnings("ignore", message="Unverified HTTPS request")


class LLMError(RuntimeError):
    pass


def _normalise_openai(result: dict) -> dict:
    choice = (result.get("choices") or [{}])[0]
    msg = choice.get("message", {}) or {}
    tcs = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function", {}) or {}
        args = fn.get("arguments", "{}")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": args}
        # "raw" keeps provider-specific fields (e.g. reasoning signatures in
        # extra_content) that must be echoed back in the next request.
        tcs.append({"id": tc.get("id") or f"call_{len(tcs)}", "name": fn.get("name", ""),
                    "arguments": args, "raw": tc})
    usage = result.get("usage") or {}
    content = msg.get("content") or ""
    # some servers return reasoning separately; we keep only the answer
    return {"content": content, "tool_calls": tcs,
            "usage": {"prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
                      "completion_tokens": int(usage.get("completion_tokens", 0) or 0)}}


class OpenAICompatClient:
    def __init__(self, cfg: dict):
        api = cfg.get("api", {})
        self.base_url = api.get("base_url", "").rstrip("/").replace("/chat/completions", "")
        key_env = api.get("api_key_env", "LLM_API_KEY")
        self.api_key = os.getenv(key_env, "")
        if not self.base_url:
            raise LLMError("api.base_url is empty in config")
        self.verify_ssl = bool(api.get("verify_ssl", True))
        self.timeout = float(api.get("timeout", 300))
        self.max_timeout_retry = int(api.get("max_timeout_retry", 2))
        self.retry_delay = float(api.get("retry_delay", 2))
        self.max_retry_delay = float(api.get("max_retry_delay", 60))
        self.max_server_error_retry = int(api.get("max_server_error_retry", 6))
        self.extra = api.get("extra_body", {}) or {}
        self.max_tokens = int(api.get("max_tokens", 4000))
        self.top_p = api.get("top_p", None)
        self.headers = {"Content-Type": "application/json"}
        if self.api_key:
            self.headers["Authorization"] = f"Bearer {self.api_key}"
        # free tiers: minimum spacing between ANY two requests (e.g. 60/RPM seconds)
        self.min_interval = float(api.get("min_interval_s", 0))
        self._lock = threading.Lock()
        self._last = 0.0

    def _throttle(self):
        if self.min_interval <= 0:
            return
        with self._lock:
            wait = self._last + self.min_interval - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _post(self, payload: dict) -> dict:
        url = f"{self.base_url}/chat/completions"
        attempt = t_attempt = s_attempt = 0
        while True:
            self._throttle()
            try:
                r = requests.post(url, headers=self.headers, data=json.dumps(payload),
                                  verify=self.verify_ssl, timeout=self.timeout)
            except requests.exceptions.Timeout:
                t_attempt += 1
                if t_attempt > self.max_timeout_retry:
                    raise LLMError(f"client timeout ({self.timeout}s) exceeded {self.max_timeout_retry}x")
                time.sleep(self.retry_delay)
                continue
            except requests.exceptions.RequestException as e:
                s_attempt += 1
                if s_attempt > self.max_server_error_retry:
                    raise LLMError(f"request failed: {e}")
                time.sleep(self.retry_delay * s_attempt)
                continue
            if r.status_code == 429:
                body = r.text[:2000].lower()
                if "per day" in body or "perday" in body or "daily" in body:
                    # daily quota exhausted: waiting minutes will not help -> infra error, block retried next run
                    raise LLMError("daily quota exhausted (429): " + r.text[:300])
                attempt += 1
                ra = r.headers.get("Retry-After")
                delay = float(ra) if ra and ra.replace(".", "", 1).isdigit() else \
                    min(self.retry_delay * attempt, self.max_retry_delay)
                time.sleep(delay)
                continue
            if r.status_code == 408:
                t_attempt += 1
                if t_attempt > self.max_timeout_retry:
                    raise LLMError("server 408 timeout repeated")
                time.sleep(self.retry_delay * (t_attempt + 1))
                continue
            if r.status_code >= 500:
                s_attempt += 1
                if s_attempt > self.max_server_error_retry:
                    raise LLMError(f"server error {r.status_code}: {r.text[:200]}")
                time.sleep(min(self.retry_delay * 2 ** s_attempt, self.max_retry_delay))
                continue
            if r.status_code >= 400:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            return r.json()

    async def chat(self, model: str, messages: list[dict], temperature: float,
                   tools: list[dict] | None = None) -> dict:
        payload: dict[str, Any] = {"model": model, "messages": messages,
                                   "temperature": temperature, "max_tokens": self.max_tokens}
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        payload.update(self.extra)
        result = await asyncio.to_thread(self._post, payload)
        return _normalise_openai(result)


# ---------------------------------------------------------------------------
# Mock client (offline pipeline test only)
# ---------------------------------------------------------------------------

class MockClient:
    """Deterministic fake LLM.

    Sub-agent: matches each log line against the quoted "Log signature" strings of the
    fault definitions present in its prompt (masked fields become wildcards) and reports
    matching lines as fault instances. Orchestrator: on the first turn calls
    retrieve_boundary_logs once (exercises the tool loop), then returns the union.
    Its only purpose is to exercise parsing, tool loop, saving and scoring.
    """

    _SIG_RE = re.compile(r'"([^"]{6,})"')

    def __init__(self, cfg: dict):
        self.cfg = cfg

    @staticmethod
    def _sig_to_regex(sig: str) -> re.Pattern:
        esc = re.escape(sig)
        for tok in ("<N>", "<HEX>", "<IP>", "<LOC>", "<PATH>", "<expression>", "<function>",
                    "<file>"):
            esc = esc.replace(re.escape(tok), ".*?")
        esc = esc.replace(r"\|", "|")
        return re.compile(esc)

    def _defs(self, text: str) -> list[tuple[int, list[re.Pattern]]]:
        out = []
        for block in re.split(r"(?m)^#\s*Anomaly ID:\s*", text)[1:]:
            m = re.match(r"(\d+)", block)
            if not m:
                continue
            fid = int(m.group(1))
            sig_line = next((l for l in block.splitlines() if l.startswith("Log signature:")), "")
            pats = [self._sig_to_regex(s) for s in self._SIG_RE.findall(sig_line)]
            if pats:
                out.append((fid, pats))
        return out

    async def chat(self, model: str, messages: list[dict], temperature: float,
                   tools: list[dict] | None = None) -> dict:
        usage = {"prompt_tokens": sum(len(str(m.get("content", ""))) // 4 for m in messages),
                 "completion_tokens": 50}
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        if not tools:  # sub-agent
            defs = self._defs(user)
            faults = []
            for line in user.splitlines():
                m = re.match(r"\[(\d+)\]", line)
                if not m:
                    continue
                lid = int(m.group(1))
                for fid, pats in defs:
                    if any(p.search(line) for p in pats):
                        faults.append({"fault_id": fid, "start_log": lid, "end_log": lid})
                        break
            ans = {"decision": "anomaly" if faults else "normal", "confidence": 0.9,
                   "faults": faults, "boundary_concern": False,
                   "reasoning": "mock signature match"}
            return {"content": json.dumps(ans), "tool_calls": [], "usage": usage}
        # orchestrator
        used_tool = any(m.get("role") == "tool" for m in messages)
        if not used_tool:
            m = re.search(r"Block range: logs (\d+)\.\.(\d+)", user)
            s = int(m.group(1)) if m else 1
            return {"content": "", "usage": usage,
                    "tool_calls": [{"id": "call_0", "name": "retrieve_boundary_logs",
                                    "arguments": {"start_id": max(1, s - 3), "end_id": s + 3}}]}
        union = []
        for line in user.splitlines():
            if line.startswith("{") and '"faults"' in line:
                try:
                    union += json.loads(line).get("faults", [])
                except json.JSONDecodeError:
                    pass
        ans = {"decision": "anomaly" if union else "normal", "confidence": 0.8,
               "faults": union, "overruled_agents": [], "pruned": [],
               "reasoning": "mock: kept union after one boundary check"}
        return {"content": json.dumps(ans), "tool_calls": [], "usage": usage}


def make_client(cfg: dict):
    prov = cfg.get("api", {}).get("provider", "openai_compat").lower()
    if prov == "mock":
        return MockClient(cfg)
    if prov in ("openai_compat", "openai", "custom", "vllm"):
        return OpenAICompatClient(cfg)
    raise LLMError(f"unknown provider {prov}")
