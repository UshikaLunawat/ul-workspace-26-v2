"""LLM access layer.

One interface (`LLM.complete` / `LLM.complete_json`) over interchangeable backends:

* GroqBackend      - Groq's OpenAI-compatible endpoint for open models (GROQ_API_KEY). Default.
* AnthropicBackend - the official `anthropic` SDK (ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN).
* ClaudeCLIBackend  - drives the Claude Code CLI headlessly (`claude -p`), for a
                      CLAUDE_CODE_OAUTH_TOKEN subscription token.
* FakeBackend       - deterministic, scripted responses for unit tests.

Every call is recorded in a Ledger (tokens + latency per stage) which also enforces the run budget.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


class BudgetExceeded(RuntimeError):
    pass


class LLMError(RuntimeError):
    pass


class DailyLimitExceeded(BudgetExceeded):
    """Provider's per-day quota is used up: retrying today is pointless, stop like a budget stop."""


# --------------------------------------------------------------------------- ledger / budget


@dataclass
class Ledger:
    max_total_tokens: int | None = None
    max_seconds: float | None = None
    started: float = field(default_factory=time.time)
    calls: list[dict] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, stage: str, model: str, tokens_in: int, tokens_out: int, seconds: float) -> None:
        with self._lock:
            self.calls.append(
                {"stage": stage, "model": model, "in": tokens_in, "out": tokens_out, "seconds": round(seconds, 2)}
            )

    @property
    def total_tokens(self) -> int:
        """New (paid) tokens only - cache hits are excluded."""
        return sum(c["in"] + c["out"] for c in self.calls if not c["stage"].endswith(":cached"))

    @property
    def cached_tokens(self) -> int:
        return sum(c["in"] + c["out"] for c in self.calls if c["stage"].endswith(":cached"))

    @property
    def elapsed(self) -> float:
        return time.time() - self.started

    def check(self) -> None:
        if self.max_total_tokens and self.total_tokens > self.max_total_tokens:
            raise BudgetExceeded(f"token budget exhausted ({self.total_tokens} > {self.max_total_tokens})")
        if self.max_seconds and self.elapsed > self.max_seconds:
            raise BudgetExceeded(f"time budget exhausted ({self.elapsed:.0f}s > {self.max_seconds}s)")

    def remaining_fraction(self) -> float:
        fracs = [1.0]
        if self.max_total_tokens:
            fracs.append(1 - self.total_tokens / self.max_total_tokens)
        if self.max_seconds:
            fracs.append(1 - self.elapsed / self.max_seconds)
        return max(0.0, min(fracs))

    def summary(self) -> dict:
        by_stage: dict[str, dict] = {}
        for c in self.calls:
            s = by_stage.setdefault(c["stage"], {"calls": 0, "tokens_in": 0, "tokens_out": 0, "seconds": 0.0})
            s["calls"] += 1
            s["tokens_in"] += c["in"]
            s["tokens_out"] += c["out"]
            s["seconds"] = round(s["seconds"] + c["seconds"], 2)
        by_model: dict[str, dict] = {}
        for c in self.calls:
            if c["stage"].endswith(":cached"):
                continue
            s = by_model.setdefault(c["model"], {"calls": 0, "tokens": 0, "fallback_calls": 0})
            s["calls"] += 1
            s["tokens"] += c["in"] + c["out"]
            s["fallback_calls"] += int(c["stage"].endswith(":fallback"))
        # Which model actually served each role (agent / judge / factory stages), cache hits included,
        # so the report can say e.g. "the agent ran on the fallback model for 80% of calls".
        by_role: dict[str, dict] = {}
        for c in self.calls:
            stage = c["stage"].split(":")[0]
            role = "agent" if stage.startswith(("agent", "chat")) else "judge" if stage.startswith(("judge", "evalgen.label_check")) else "factory"
            r = by_role.setdefault(role, {})
            r[c["model"]] = r.get(c["model"], 0) + 1
        cached = sum(1 for c in self.calls if c["stage"].endswith(":cached"))
        return {
            "total_calls": len(self.calls),
            "cached_calls": cached,
            "cached_tokens_original": self.cached_tokens,
            "by_role_model": by_role,
            "total_tokens": self.total_tokens,
            "elapsed_seconds": round(self.elapsed, 1),
            "budget": {"max_total_tokens": self.max_total_tokens, "max_seconds": self.max_seconds},
            "by_stage": by_stage,
            "by_model": by_model,
        }


# --------------------------------------------------------------------------- backends


@dataclass
class Completion:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0


class AnthropicBackend:
    name = "anthropic-sdk"

    def __init__(self) -> None:
        import anthropic  # imported lazily so tests run without credentials

        self._anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=4)

    def complete(self, system: str, messages: list[dict], model: str, max_tokens: int, effort: str | None) -> Completion:
        kwargs: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "system": system, "messages": messages}
        if effort:
            kwargs["output_config"] = {"effort": effort}
        try:
            resp = self.client.messages.create(**kwargs)
        except self._anthropic.BadRequestError as e:  # e.g. effort unsupported on a configured model
            if effort and "effort" in str(e).lower():
                kwargs.pop("output_config", None)
                resp = self.client.messages.create(**kwargs)
            else:
                raise LLMError(str(e)) from e
        except self._anthropic.APIStatusError as e:
            raise LLMError(f"API error {e.status_code}: {e.message}") from e
        except self._anthropic.APIConnectionError as e:
            raise LLMError(f"connection error: {e}") from e
        if resp.stop_reason == "refusal":
            raise LLMError("model declined the request (stop_reason=refusal)")
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return Completion(text, resp.usage.input_tokens, resp.usage.output_tokens)


class ProviderUnavailable(DailyLimitExceeded):
    """The provider for this model has no credential configured - skip it like an exhausted model."""


PROVIDERS = {
    # name: (chat completions URL, API key env var)
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "cerebras": ("https://api.cerebras.ai/v1/chat/completions", "CEREBRAS_API_KEY"),
}


def split_model(model: str) -> tuple[str, str]:
    """'cerebras:gpt-oss-120b' -> ('cerebras', 'gpt-oss-120b'); no prefix means Groq."""
    if ":" in model and model.split(":", 1)[0] in PROVIDERS:
        p, m = model.split(":", 1)
        return p, m
    return "groq", model


class GroqBackend:
    """OpenAI-compatible chat completions for open models, routed per model to Groq or Cerebras.

    Model ids carry an optional provider prefix ("cerebras:gpt-oss-120b"); bare ids go to Groq.
    Plain HTTP (urllib) so there is no extra dependency. Handles 429/5xx with backoff, tracks the
    per-minute token bucket from response headers, and reports daily-quota exhaustion so the LLM
    layer can fall back to the next model/provider in the role's pool.
    """

    name = "groq"  # config key for the open-model roles
    URL = PROVIDERS["groq"][0]
    MAX_WAIT_PER_CALL = 180.0  # seconds of rate-limit retries before falling through to the next model

    def __init__(self) -> None:
        self.keys = {p: os.environ.get(env, "") for p, (_, env) in PROVIDERS.items()}
        if not any(self.keys.values()):
            raise LLMError("no open-model provider key set (GROQ_API_KEY or CEREBRAS_API_KEY)")
        self.key = self.keys.get("groq", "")

    # Per-model view of the server's token bucket, updated from x-ratelimit-* response headers.
    _limits: dict[str, dict] = {}
    _locks: dict[str, threading.Lock] = {}
    _guard = threading.Lock()

    @staticmethod
    def _parse_duration(s: str | None) -> float:
        """'16.454s', '1m26.4s', '247ms', '2h3m' -> seconds."""
        if not s:
            return 0.0
        total = 0.0
        for num, unit in __import__("re").findall(r"([\d.]+)(ms|h|m|s)", s):
            total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600}[unit]
        return total

    def _wait_for_capacity(self, model: str, need: int) -> None:
        with GroqBackend._guard:
            lock = GroqBackend._locks.setdefault(model, threading.Lock())
        with lock:
            st = GroqBackend._limits.get(model)
            if st and (st["remaining"] < need or st.get("req_remaining", 1) <= 0) and time.time() < st["reset_at"]:
                time.sleep(max(0.0, st["reset_at"] - time.time()) + 0.3)
                st["remaining"], st["req_remaining"] = st["limit"], 1
            if st and "req_remaining" in st:
                st["req_remaining"] -= 1
            if st:  # optimistic local decrement so parallel threads don't all fire at once
                st["remaining"] = st["remaining"] - need if time.time() < st["reset_at"] else st["limit"] - need

    def _update_limits(self, model: str, headers) -> None:
        """Groq sends x-ratelimit-*-tokens; Cerebras sends x-ratelimit-*-tokens-minute and
        *-requests-minute (e.g. 5 requests/min on gpt-oss-120b) - both feed the same bucket."""
        if headers is None:
            return

        def get(*names):
            for n in names:
                v = headers.get(n)
                if v is not None:
                    return v
            return None

        try:
            lim = int(get("x-ratelimit-limit-tokens", "x-ratelimit-limit-tokens-minute"))
            rem = int(get("x-ratelimit-remaining-tokens", "x-ratelimit-remaining-tokens-minute"))
        except (TypeError, ValueError):
            return
        reset_raw = get("x-ratelimit-reset-tokens", "x-ratelimit-reset-tokens-minute")
        reset = self._parse_duration(reset_raw) if reset_raw and not str(reset_raw).replace(".", "").isdigit() else float(reset_raw or 60)
        st = {"limit": lim, "remaining": rem, "reset_at": time.time() + min(reset, 60)}
        req_rem = get("x-ratelimit-remaining-requests-minute")
        if req_rem is not None:
            try:
                st["req_remaining"] = int(req_rem)
            except ValueError:
                pass
        GroqBackend._limits[model] = st

    def complete(self, system: str, messages: list[dict], model: str, max_tokens: int, effort: str | None) -> Completion:
        import re
        import urllib.error
        import urllib.request

        full_model = model
        provider, model = split_model(model)
        key = self.keys.get(provider, "")
        if not key:
            err = ProviderUnavailable(f"{provider} has no API key configured ({PROVIDERS[provider][1]})")
            err.retry_after = 10**9
            err.model = full_model
            raise err
        url = PROVIDERS[provider][0]
        pname = provider.capitalize()

        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "system", "content": system}] + messages,
            "max_completion_tokens": max_tokens,
        }
        if effort and "gpt-oss" in model:
            body["reasoning_effort"] = effort  # low | medium | high
        if "qwen" in model and provider == "groq":
            body["reasoning_format"] = "hidden"  # keep <think> text out of the JSON reply
            if effort:
                body["reasoning_effort"] = effort  # qwen3: "none" | "default"
        data = json.dumps(body).encode("utf-8")
        model = full_model  # rate-limit bookkeeping is per provider+model
        # Groq counts prompt + max_completion_tokens against the per-minute budget.
        need = len(data) // 3 + max_tokens
        delay = 5.0
        attempts = 40
        slept = 0.0
        payload = None
        for attempt in range(attempts):
            self._wait_for_capacity(model, need)
            req = urllib.request.Request(
                url,
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {key}",
                    "User-Agent": "forgeai/0.1",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    self._update_limits(model, r.headers)
                    payload = json.loads(r.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "ignore")[:500]
                self._update_limits(model, e.headers)
                day_left = []
                for h in ("x-ratelimit-remaining-tokens-day", "x-ratelimit-remaining-requests-day"):
                    v = e.headers.get(h) if e.headers else None
                    try:
                        day_left.append(float(v))
                    except (TypeError, ValueError):
                        pass
                # Daily cap: explicit wording, or the day counter can't cover this request.
                daily = e.code == 402 or (e.code == 429 and (re.search(r"per[ _-]?day|\bdaily\b|\(TPD\)|\(RPD\)", detail, re.I) or (day_left and min(day_left) < need)))
                if not daily and e.code in (429, 500, 502, 503, 504) and slept > self.MAX_WAIT_PER_CALL:
                    # Never let one call stall a run: hand over to the next model in the pool.
                    err = ProviderUnavailable(f"{pname} {model} still throttled after {slept:.0f}s of retries: {detail[:200]}")
                    err.retry_after = 300.0
                    err.model = model
                    raise err from e
                if daily:
                    m = re.search(r"try again in ([\dhms.]+)", detail)
                    err = DailyLimitExceeded(f"{pname} quota exhausted for {model}: {detail[:300]}")
                    err.retry_after = self._parse_duration(m.group(1)) if m else 3600.0
                    err.model = model
                    raise err from e
                if e.code in (429, 500, 502, 503, 504) and attempt < attempts - 1:
                    m = re.search(r"try again in ([\dhms.]+)", detail)
                    retry_after = e.headers.get("retry-after")
                    wait = self._parse_duration(m.group(1)) if m else (float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay)
                    w = min(wait + 0.5, 120)
                    time.sleep(w)
                    slept += w
                    delay = min(delay * 2, 60)
                    continue
                raise LLMError(f"{pname} HTTP {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt < 7:
                    time.sleep(delay)
                    delay = min(delay * 2, 60)
                    continue
                raise LLMError(f"{pname} connection error: {e}") from e
        choice = payload["choices"][0]
        text = choice["message"].get("content") or ""
        text = re.sub(r"(?s)<think>.*?</think>", "", text).strip()  # reasoning models without a hide flag
        usage = payload.get("usage") or {}
        if choice.get("finish_reason") == "length" and max_tokens < 6000:
            # cut off (often by reasoning eating the allowance) - retry once with more room
            return self.complete(system, messages, model, min(6000, max_tokens * 2), effort)
        return Completion(text, int(usage.get("prompt_tokens", 0)), int(usage.get("completion_tokens", 0)))


class ClaudeCLIBackend:
    """Headless Claude Code (`claude -p`). Used when only a subscription OAuth token is available."""

    name = "claude-code-cli"

    def __init__(self) -> None:
        exe = shutil.which("claude")
        if not exe:
            raise LLMError("Claude Code CLI ('claude') not found on PATH")
        self.exe = exe

    def complete(self, system: str, messages: list[dict], model: str, max_tokens: int, effort: str | None) -> Completion:
        # Flatten the conversation into one prompt; the CLI is single-shot here.
        parts = []
        for m in messages:
            role = "USER" if m["role"] == "user" else "ASSISTANT"
            content = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
            parts.append(f"[{role}]\n{content}")
        prompt = "\n\n".join(parts)
        cmd = [self.exe, "-p", "--output-format", "json", "--model", model, "--system-prompt", system, "--max-turns", "1"]
        proc = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=600)
        if proc.returncode != 0:
            raise LLMError(f"claude CLI failed: {proc.stderr.strip()[:500]}")
        data = json.loads(proc.stdout)
        if data.get("is_error"):
            raise LLMError(f"claude CLI error: {data.get('result')}")
        usage = data.get("usage") or {}
        return Completion(
            data.get("result", ""),
            int(usage.get("input_tokens", 0)) + int(usage.get("cache_read_input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )


class FakeBackend:
    """Scripted backend for tests: handler(system, last_user_text, model) -> str."""

    name = "fake"

    def __init__(self, handler: Callable[[str, str, str], str]) -> None:
        self.handler = handler

    def complete(self, system: str, messages: list[dict], model: str, max_tokens: int, effort: str | None) -> Completion:
        last = messages[-1]["content"]
        text = self.handler(system, last if isinstance(last, str) else json.dumps(last), model)
        return Completion(text, len(system) // 4 + len(str(last)) // 4, len(text) // 4)


def detect_backend() -> tuple[str, str]:
    """Return (backend_name, explanation) without revealing any secret."""
    have = [p for p, (_, env) in PROVIDERS.items() if os.environ.get(env)]
    if have:
        return "groq", f"open-model providers configured: {', '.join(have)}"
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        key = os.environ.get("ANTHROPIC_API_KEY") or ""
        if key.startswith("sk-ant-oat"):
            return "claude-code-cli", "ANTHROPIC_API_KEY holds a subscription (oat) token; use CLAUDE_CODE_OAUTH_TOKEN + Claude Code CLI"
        return "anthropic-sdk", "API credential found in environment"
    if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return "claude-code-cli", "CLAUDE_CODE_OAUTH_TOKEN found; using the Claude Code CLI headlessly"
    return "none", "no LLM credential found (set GROQ_API_KEY, or ANTHROPIC_API_KEY / CLAUDE_CODE_OAUTH_TOKEN)"


def make_backend(name: str | None = None):
    name = name or os.environ.get("FORGEAI_BACKEND") or detect_backend()[0]
    if name == "groq":
        return GroqBackend()
    if name == "anthropic-sdk":
        return AnthropicBackend()
    if name == "claude-code-cli":
        return ClaudeCLIBackend()
    raise LLMError(detect_backend()[1])


# --------------------------------------------------------------------------- JSON helpers


def extract_json(text: str) -> Any:
    """Parse the first JSON object/array in a model reply (tolerates code fences and prose)."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start = t.find(opener)
        while start != -1:
            depth, in_str, esc = 0, False, False
            for i in range(start, len(t)):
                ch = t[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(t[start : i + 1])
                        except json.JSONDecodeError:
                            break
            start = t.find(opener, start + 1)
    raise ValueError("no JSON value found in model output")


_TYPES = {
    "object": dict,
    "array": list,
    "string": str,
    "boolean": bool,
    "integer": int,
    "number": (int, float),
}


def validate(value: Any, schema: dict, path: str = "$") -> list[str]:
    """Small JSON-schema subset validator: type, required, properties, items, enum."""
    errors: list[str] = []
    typ = schema.get("type")
    if typ:
        types = typ if isinstance(typ, list) else [typ]
        ok = any(
            isinstance(value, _TYPES[t]) and not (t in ("integer", "number") and isinstance(value, bool))
            for t in types
            if t in _TYPES
        ) or ("null" in types and value is None)
        if not ok:
            return [f"{path}: expected {typ}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} not in {schema['enum']}")
    if isinstance(value, dict):
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key '{req}'")
        for k, sub in schema.get("properties", {}).items():
            if k in value:
                errors.extend(validate(value[k], sub, f"{path}.{k}"))
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors


# --------------------------------------------------------------------------- facade


class LLM:
    def __init__(self, cfg: dict, backend=None, ledger: Ledger | None = None) -> None:
        self.cfg = cfg
        self.backend = backend if backend is not None else make_backend()
        self.ledger = ledger or Ledger(
            max_total_tokens=cfg["budget"]["max_total_tokens"], max_seconds=cfg["budget"]["max_seconds"]
        )
        self._exhausted: dict[str, float] = {}  # model -> time its daily quota frees up

    def fresh_run(self) -> "LLM":
        """A client for one new run: same backend and quota knowledge, but its own budget clock and
        token count. A long-lived process (the web UI) must not charge every build for the time and
        tokens of everything that ran before it."""
        run = LLM(self.cfg, backend=self.backend)
        run._exhausted = self._exhausted  # shared: a provider's daily cap applies to every run
        return run

    def models_for(self, role: str) -> list[tuple[str, str | None]]:
        """Ordered model pool for a role: the primary model first, then daily-limit fallbacks.
        Config values may be a single model or a list."""
        models = self.cfg["models"]
        m = models.get(self.backend.name) or models.get("fake")
        if role == "judge":
            names, effort = m["judge"], m.get("judge_effort")
        elif role == "agent":  # the generated agent; defaults to the worker model
            names, effort = m.get("agent") or m["worker"], m.get("agent_effort", m.get("worker_effort"))
        else:
            names, effort = m["worker"], m.get("worker_effort")
        names = names if isinstance(names, list) else [names]
        efforts = m.get("fallback_efforts", {})
        return [(n, effort if i == 0 else efforts.get(n, "low" if "gpt-oss" in n else None)) for i, n in enumerate(names)]

    def model_for(self, role: str) -> tuple[str, str | None]:
        return self.models_for(role)[0]

    # ------------------------------------------------------------------ disk cache
    def _cache_path(self, key: str):
        from pathlib import Path

        from forgeai.config import ROOT

        d = Path(self.cfg.get("cache_dir") or ROOT / ".forgeai_cache")
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{key}.json"

    def _cache_key(self, model: str, system: str, messages: list[dict], max_tokens: int) -> str:
        import hashlib

        blob = json.dumps([self.backend.name, model, system, messages, max_tokens], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def complete(
        self,
        system: str,
        prompt: str | list[dict],
        *,
        stage: str,
        role: str = "worker",
        max_tokens: int = 2000,
        enforce_budget: bool = True,
    ) -> str:
        if enforce_budget:
            self.ledger.check()
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        use_cache = self.cfg.get("cache") and self.backend.name != "fake"
        pool = self.models_for(role)
        # Cache hit on any model of the pool counts (an earlier run may have used a fallback).
        if use_cache:
            for model, _ in pool:
                path = self._cache_path(self._cache_key(model, system, messages, max_tokens))
                if path.exists():
                    try:
                        hit = json.loads(path.read_text(encoding="utf-8"))
                        self.ledger.record(stage + ":cached", model, int(hit.get("in", 0)), int(hit.get("out", 0)), 0.0)
                        return hit["text"]
                    except (OSError, ValueError, KeyError):
                        pass
        # Interactive chat never parks a user for minutes: fall through the pool, then fail fast.
        max_wait = 0.0 if stage.startswith("chat") else float(self.cfg.get("daily_limit_max_wait", 900))
        while True:
            last_err = None
            for model, effort in pool:
                if self._exhausted.get(model, 0) > time.time():
                    continue
                t0 = time.time()
                try:
                    comp = self.backend.complete(system, messages, model, max_tokens, effort)
                except DailyLimitExceeded as e:
                    self._exhausted[model] = time.time() + getattr(e, "retry_after", 3600)
                    last_err = e
                    continue
                stage_label = stage if model == pool[0][0] else f"{stage}:fallback"
                self.ledger.record(stage_label, model, comp.tokens_in, comp.tokens_out, time.time() - t0)
                if use_cache and comp.text.strip():
                    try:
                        self._cache_path(self._cache_key(model, system, messages, max_tokens)).write_text(json.dumps({"text": comp.text, "in": comp.tokens_in, "out": comp.tokens_out}, ensure_ascii=False), encoding="utf-8")
                    except OSError:
                        pass
                return comp.text
            # every model in the pool is at its daily cap: wait if it frees up soon, else stop
            soonest = min(self._exhausted.get(m, 0) for m, _ in pool) - time.time()
            led = self.ledger
            over_budget = enforce_budget and led.max_seconds and led.elapsed + soonest > led.max_seconds
            if soonest <= max_wait and not over_budget:
                time.sleep(max(1.0, soonest) + 1)
                continue
            if over_budget:
                raise BudgetExceeded(f"waiting {soonest:.0f}s for quota would exceed the time budget")
            raise LLMError("All models for this agent have used their free daily quota - please try again later.") if stage.startswith("chat") else (last_err or DailyLimitExceeded(f"all models for role '{role}' are at their daily limit"))

    def complete_json(
        self,
        system: str,
        prompt: str,
        *,
        schema: dict | None = None,
        stage: str,
        role: str = "worker",
        max_tokens: int = 2000,
        retries: int = 1,
        enforce_budget: bool = True,
    ) -> Any:
        """Ask for JSON, parse it, validate it; on failure re-ask once with the error, then fail loudly."""
        messages: list[dict] = [{"role": "user", "content": prompt}]
        last_err = ""
        for attempt in range(retries + 1):
            text = self.complete(
                system, messages, stage=stage, role=role, max_tokens=max_tokens, enforce_budget=enforce_budget
            )
            try:
                data = extract_json(text)
                errs = validate(data, schema) if schema else []
                if not errs:
                    return data
                last_err = "; ".join(errs[:5])
            except ValueError as e:
                last_err = str(e)
            messages = messages + [
                {"role": "assistant", "content": text or "(empty)"},
                {
                    "role": "user",
                    "content": f"Your reply was not valid: {last_err}. Reply again with ONLY the corrected JSON, no prose.",
                },
            ]
        raise LLMError(f"[{stage}] model did not return valid JSON after {retries + 1} attempts: {last_err}")
