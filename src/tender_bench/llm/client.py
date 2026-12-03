"""The one model-call seam. Every method, judge and smoke test goes through ModelClient.

Responsibilities, in order of a call:
  1. guards   - live calls need explicit spend approval and a budget; never inside pytest
  2. replay   - in replay mode answer from the cassette and HARD-FAIL on a miss
  3. limiter  - RPM sliding window, daily request allowance (persisted), recorded as wait_ms
  4. retry    - backoff on 429/5xx/timeouts, recorded as wait_ms and retries
  5. meter    - tokens, latency, status, request hash -> CallRecord
  6. record   - append request/response bodies to the cassette (the raw transcript)
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from zoneinfo import ZoneInfo

from tender_bench.hashing import sha256_text
from tender_bench.llm.cassette import Cassette
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.transports import (
    GEMINI_OPENAI_BASE,
    GeminiNativeTransport,
    OpenAICompatTransport,
    Transport,
)
from tender_bench.llm.types import (
    BudgetExceeded,
    ChatRequest,
    ChatResponse,
    EmbedRequest,
    EmbedResponse,
    LLMError,
    RawUsage,
    SpendRefused,
    TransientError,
)
from tender_bench.schemas import CallRecord, EmbeddingConfig, ModelConfig, Totals
from tender_bench.tokens import approx_tokens

Mode = Literal["live", "record", "replay"]

# Stack of active track() buckets; a call is appended to every one, so tracks can nest.
_TRACK: contextvars.ContextVar[tuple[list[CallRecord], ...]] = contextvars.ContextVar(
    "bench_track", default=()
)
_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class ModelMismatch(LLMError):
    """A method asked for a model other than the one this client is configured for.

    VISION: a method never gets a different model to help it win.
    """


@dataclass
class ChatResult:
    text: str
    call: CallRecord
    finish_reason: str | None = None


@dataclass
class EmbedResult:
    vectors: list[list[float]]
    call: CallRecord


class RateLimiter:
    """RPM sliding window plus a persisted daily request allowance (Pacific-day reset)."""

    def __init__(
        self,
        rpm: int | None = None,
        max_rpd: int | None = None,
        state_path: Path | None = None,
        *,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] | None = None,
    ):
        self.rpm = rpm
        self.max_rpd = max_rpd
        self.state_path = state_path
        self._sleep = sleep
        self._clock = clock
        self._now = now or (lambda: datetime.now(ZoneInfo("America/Los_Angeles")))
        self._stamps: list[float] = []
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a call is allowed. Returns seconds slept. Raises when the day is spent."""
        waited = 0.0
        with self._lock:
            self._check_daily()
            if self.rpm:
                while True:
                    now = self._clock()
                    self._stamps = [t for t in self._stamps if now - t < 60.0]
                    if len(self._stamps) < self.rpm:
                        break
                    delay = 60.0 - (now - self._stamps[0]) + 0.01
                    self._sleep(delay)
                    waited += delay
                self._stamps.append(self._clock())
        return waited

    def _check_daily(self) -> None:
        if not self.max_rpd:
            return
        today = self._now().date().isoformat()
        state: dict[str, Any] = {"date": today, "count": 0}
        if self.state_path and self.state_path.exists():
            with contextlib.suppress(ValueError, OSError):
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if loaded.get("date") == today:
                    state = loaded
        if state["count"] >= self.max_rpd:
            raise BudgetExceeded(
                f"daily request allowance of {self.max_rpd} is used up for {today} (Pacific)"
            )
        state["count"] += 1
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(json.dumps(state), encoding="utf-8")


class SpendGuard:
    """Refuses live calls without explicit approval, and stops when the budget is used up."""

    def __init__(self, allow_spend: bool = False, budget_usd: float | None = None):
        self.allow_spend = allow_spend
        self.budget_usd = budget_usd
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def check_start(self) -> None:
        if os.environ.get("PYTEST_CURRENT_TEST"):
            raise SpendRefused("live model calls are refused inside pytest (tests spend no quota)")
        if not self.allow_spend:
            raise SpendRefused("live mode needs --allow-spend (an explicit, deliberate run)")
        if self.budget_usd is None or self.budget_usd <= 0:
            raise SpendRefused("live mode needs a positive --budget-usd")

    def before_call(self) -> None:
        self.check_start()
        with self._lock:
            if self.budget_usd is not None and self.spent_usd >= self.budget_usd:
                raise BudgetExceeded(
                    f"budget {self.budget_usd} USD used up "
                    f"(spent {self.spent_usd:.4f} at list price)"
                )

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent_usd += usd


class EmbedCache:
    """Embeddings keyed by (model, text hash). Saves quota only: cached calls still count their
    tokens, so cost reporting stays honest."""

    def __init__(self, directory: Path | None = None):
        self.dir = Path(directory) if directory else None
        self._mem: dict[str, tuple[list[float], int, bool]] = {}

    @staticmethod
    def key(model: str, text: str) -> str:
        return sha256_text(model + "\x00" + text)

    def get(self, model: str, text: str) -> tuple[list[float], int, bool] | None:
        k = self.key(model, text)
        if k in self._mem:
            return self._mem[k]
        if self.dir:
            p = self.dir / f"{k}.json"
            if p.exists():
                d = json.loads(p.read_text(encoding="utf-8"))
                self._mem[k] = (d["v"], d["tok"], d["est"])
                return self._mem[k]
        return None

    def put(self, model: str, text: str, vec: list[float], tokens: int, estimated: bool) -> None:
        k = self.key(model, text)
        self._mem[k] = (vec, tokens, estimated)
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / f"{k}.json").write_text(
                json.dumps({"v": vec, "tok": tokens, "est": estimated}), encoding="utf-8"
            )


class ModelClient:
    def __init__(
        self,
        *,
        chat_cfg: ModelConfig | None = None,
        embed_cfg: EmbeddingConfig | None = None,
        chat_transport: Transport | None = None,
        embed_transport: Transport | None = None,
        mode: Mode = "replay",
        cassette_path: Path | None = None,
        pricing: Pricing | None = None,
        guard: SpendGuard | None = None,
        limiter: RateLimiter | None = None,
        embed_cache: EmbedCache | None = None,
        max_retries: int = 5,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.chat_cfg = chat_cfg
        self.embed_cfg = embed_cfg
        self.chat_transport = chat_transport
        self.embed_transport = embed_transport
        self.mode: Mode = mode
        self.pricing = pricing
        self.guard = guard or SpendGuard()
        self.limiter = limiter or RateLimiter()
        self.embed_cache = embed_cache or EmbedCache()
        self.max_retries = max_retries
        self._sleep = sleep
        self.cassette = Cassette(cassette_path) if cassette_path else None
        self.calls: list[CallRecord] = []
        self._lock = threading.Lock()
        if mode == "replay" and self.cassette is None:
            raise ValueError("replay mode needs a cassette path")
        if mode == "record" and self.cassette is None:
            raise ValueError("record mode needs a cassette path")
        if mode in ("live", "record"):
            self.guard.check_start()
            if pricing is None:
                raise SpendRefused("live mode needs a pricing file (cost must be computable)")
            # Fail before the first paid call if a configured model has no price.
            if chat_cfg:
                pricing.chat_cost(chat_cfg.id, 0, 0, 0, 0)
            if embed_cfg:
                pricing.embed_cost(embed_cfg.id, 0)

    # ------------------------------------------------------------------ tracking

    @contextlib.contextmanager
    def track(self) -> Iterator[list[CallRecord]]:
        """Collect the calls made inside the block (per task, safe with 2 worker threads)."""
        bucket: list[CallRecord] = []
        token = _TRACK.set((*_TRACK.get(), bucket))
        try:
            yield bucket
        finally:
            _TRACK.reset(token)

    def _log(self, rec: CallRecord) -> None:
        with self._lock:
            self.calls.append(rec)
        for bucket in _TRACK.get():
            bucket.append(rec)

    # ------------------------------------------------------------------ chat

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> ChatResult:
        cfg = self.chat_cfg
        if cfg is None:
            raise LLMError("this client has no chat model configured")
        if model is not None and model != cfg.id:
            raise ModelMismatch(f"asked for model {model!r} but this run is pinned to {cfg.id!r}")
        adaptations: list[str] = []
        json_requested = bool(response_format and response_format.get("type") == "json_object")
        sent_format = response_format
        if json_requested and cfg.json_object_mode == "prompt":
            sent_format = None
            adaptations.append("json_object_not_sent")
        req = ChatRequest(
            model=cfg.id,
            messages=messages,
            temperature=temperature,
            response_format=sent_format,
            params={**cfg.params, **(params or {})},
        )
        resp, meta = self._execute(req, self._chat_transport_call)
        assert isinstance(resp, ChatResponse)
        text = resp.text
        if json_requested:
            m = _FENCE.match(text)
            if m:
                text = m.group(1)
                adaptations.append("code_fence_stripped")
        rec = self._chat_record(cfg, req, resp, meta, adaptations)
        self._log(rec)
        return ChatResult(text=text, call=rec, finish_reason=resp.finish_reason)

    def _chat_transport_call(self, req: ChatRequest | EmbedRequest) -> ChatResponse:
        if self.chat_transport is None:
            raise LLMError("no chat transport configured")
        assert isinstance(req, ChatRequest)
        return self.chat_transport.chat(req)

    def _chat_record(
        self,
        cfg: ModelConfig,
        req: ChatRequest,
        resp: ChatResponse,
        meta: dict[str, Any],
        adaptations: list[str],
    ) -> CallRecord:
        u: RawUsage = resp.usage
        estimated = u.prompt_tokens is None
        in_tok = (
            u.prompt_tokens
            if u.prompt_tokens is not None
            else approx_tokens(json.dumps(req.canonical()["messages"], ensure_ascii=False))
        )
        completion = u.completion_tokens if u.completion_tokens is not None else None
        if completion is None:
            completion = approx_tokens(resp.text)
            estimated = True
        thinking = u.thinking_tokens or 0
        out_tok = max(completion - thinking, 0) if u.completion_includes_thinking else completion
        return CallRecord(
            kind="chat",
            model=cfg.id,
            in_tok=in_tok,
            out_tok=out_tok,
            thinking_tok=thinking,
            cached_tok=u.cached_tokens or 0,
            latency_ms=meta["latency_ms"],
            wait_ms=meta["wait_ms"],
            retries=meta["retries"],
            status="ok",
            request_sha=req.sha(),
            replayed=meta["replayed"],
            tokens_estimated=estimated,
            adaptations=adaptations,
        )

    # ------------------------------------------------------------------ embeddings

    def embed(self, inputs: list[str], *, model: str | None = None) -> EmbedResult:
        cfg = self.embed_cfg
        if cfg is None:
            raise LLMError("this client has no embedding model configured")
        if model is not None and model != cfg.id:
            raise ModelMismatch(
                f"asked for embedder {model!r} but this run is pinned to {cfg.id!r}"
            )
        cached = [self.embed_cache.get(cfg.id, t) for t in inputs]
        miss_idx = [i for i, c in enumerate(cached) if c is None]
        vectors: list[list[float] | None] = [c[0] if c else None for c in cached]
        tokens_total = sum(c[1] for c in cached if c)
        estimated = any(c[2] for c in cached if c)
        meta: dict[str, Any] = {"latency_ms": 0, "wait_ms": 0, "retries": 0, "replayed": False}
        sha = ""
        if miss_idx:
            req = EmbedRequest(model=cfg.id, inputs=[inputs[i] for i in miss_idx])
            sha = req.sha()
            resp, meta = self._execute(req, self._embed_transport_call)
            assert isinstance(resp, EmbedResponse)
            if len(resp.vectors) != len(miss_idx):
                raise LLMError(
                    f"embedder returned {len(resp.vectors)} vectors for {len(miss_idx)} inputs"
                )
            fresh_est = resp.tokens is None
            fresh_tokens = (
                resp.tokens
                if resp.tokens is not None
                else sum(approx_tokens(inputs[i]) for i in miss_idx)
            )
            estimated = estimated or fresh_est
            # Spread the batch token count over the inputs so a later cache hit reports a share.
            weights = [max(approx_tokens(inputs[i]), 1) for i in miss_idx]
            wsum = sum(weights)
            for i, v, w in zip(miss_idx, resp.vectors, weights, strict=True):
                share = max(round(fresh_tokens * w / wsum), 1)
                vectors[i] = v
                self.embed_cache.put(cfg.id, inputs[i], v, share, fresh_est)
            tokens_total += fresh_tokens
        rec = CallRecord(
            kind="embed",
            model=cfg.id,
            in_tok=tokens_total,
            latency_ms=meta["latency_ms"],
            wait_ms=meta["wait_ms"],
            retries=meta["retries"],
            status="ok",
            request_sha=sha,
            replayed=meta["replayed"],
            tokens_estimated=estimated,
            from_embed_cache=not miss_idx,
        )
        self._log(rec)
        return EmbedResult(vectors=[v for v in vectors if v is not None], call=rec)

    def _embed_transport_call(self, req: ChatRequest | EmbedRequest) -> EmbedResponse:
        if self.embed_transport is None:
            raise LLMError("no embedding transport configured")
        assert isinstance(req, EmbedRequest)
        return self.embed_transport.embed(req)

    # ------------------------------------------------------------------ core

    def _execute(
        self,
        req: ChatRequest | EmbedRequest,
        call: Callable[[ChatRequest | EmbedRequest], ChatResponse | EmbedResponse],
    ) -> tuple[ChatResponse | EmbedResponse, dict[str, Any]]:
        is_chat = isinstance(req, ChatRequest)
        from_json = ChatResponse.from_json if is_chat else EmbedResponse.from_json
        if self.mode == "replay":
            assert self.cassette is not None
            entry = self.cassette.lookup(req)
            meta = {
                "latency_ms": int(entry.get("latency_ms", 0)),
                "wait_ms": 0,
                "retries": 0,
                "replayed": True,
            }
            return from_json(entry["response"]), meta
        wait = 0.0
        retries = 0
        while True:
            self.guard.before_call()
            wait += self.limiter.acquire()
            t0 = time.perf_counter()
            try:
                resp = call(req)
            except TransientError as e:
                spent = time.perf_counter() - t0
                if retries >= self.max_retries:
                    raise
                delay = e.retry_after if e.retry_after is not None else min(60.0, 2.0**retries)
                self._sleep(delay)
                wait += delay + spent
                retries += 1
                continue
            latency_ms = int((time.perf_counter() - t0) * 1000)
            break
        meta = {
            "latency_ms": latency_ms,
            "wait_ms": int(wait * 1000),
            "retries": retries,
            "replayed": False,
        }
        self._account(req, resp)
        if self.mode == "record" and self.cassette is not None:
            self.cassette.append(req, resp.to_json(), latency_ms)
        return resp, meta

    def _account(self, req: ChatRequest | EmbedRequest, resp: ChatResponse | EmbedResponse) -> None:
        if self.pricing is None:
            return
        if isinstance(req, ChatRequest) and isinstance(resp, ChatResponse):
            u = resp.usage
            in_tok = u.prompt_tokens or approx_tokens(json.dumps(req.canonical()["messages"]))
            completion = u.completion_tokens or approx_tokens(resp.text)
            think = u.thinking_tokens or 0
            out = max(completion - think, 0) if u.completion_includes_thinking else completion
            cost, _ = self.pricing.chat_cost(req.model, in_tok, out, think, u.cached_tokens or 0)
            self.guard.add(cost)
        elif isinstance(req, EmbedRequest) and isinstance(resp, EmbedResponse):
            tokens = resp.tokens or sum(approx_tokens(t) for t in req.inputs)
            self.guard.add(self.pricing.embed_cost(req.model, tokens))


# ---------------------------------------------------------------------- metering helper


def totals_from_calls(
    calls: list[CallRecord],
    pricing: Pricing,
    billing: dict[str, str],
) -> Totals:
    """Aggregate call records into row totals and price them offline."""
    t = Totals()
    for c in calls:
        if c.kind == "chat":
            t.chat_calls += 1
            t.in_tok += c.in_tok
            t.out_tok += c.out_tok
            t.thinking_tok += c.thinking_tok
            t.cached_tok += c.cached_tok
            lst, cached = pricing.chat_cost(
                c.model, c.in_tok, c.out_tok, c.thinking_tok, c.cached_tok
            )
        else:
            t.embed_calls += 1
            t.embed_tok += c.in_tok
            lst = cached = pricing.embed_cost(c.model, c.in_tok)
        t.cost_usd_list += lst
        t.cost_usd_cached += cached
        if billing.get(c.model, "paid") == "paid":
            t.cost_usd_billed += lst
        t.latency_ms_provider += c.latency_ms
        t.wait_ms += c.wait_ms
    return t


# ---------------------------------------------------------------------- OpenAI-shaped shim


class OpenAIShim:
    """Exposes only `.chat.completions.create` and `.embeddings.create`, which is all the
    unchanged upstream density-rag code touches. Metering, replay and guards live behind it."""

    def __init__(self, client: ModelClient):
        self._client = client
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat_create))
        self.embeddings = SimpleNamespace(create=self._embed_create)

    def _chat_create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        **extra: Any,
    ) -> Any:
        r = self._client.chat(
            messages,
            model=model,
            temperature=temperature,
            response_format=response_format,
            params=extra or None,
        )
        c = r.call
        prompt = c.in_tok
        completion = c.out_tok + c.thinking_tok
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(role="assistant", content=r.text),
                    finish_reason=r.finish_reason,
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=prompt + completion,
            ),
        )

    def _embed_create(self, *, model: str, input: list[str], **_: Any) -> Any:
        inputs = [input] if isinstance(input, str) else list(input)
        r = self._client.embed(inputs, model=model)
        return SimpleNamespace(
            data=[SimpleNamespace(embedding=v, index=i) for i, v in enumerate(r.vectors)],
            usage=SimpleNamespace(prompt_tokens=r.call.in_tok, total_tokens=r.call.in_tok),
        )


# ---------------------------------------------------------------------- factory


def make_transport(
    cfg: ModelConfig | EmbeddingConfig, *, kind: Literal["chat", "embed"]
) -> Transport:
    """Build the HTTP transport a config asks for. Keys are read from the environment."""
    if isinstance(cfg, ModelConfig) and cfg.provider == "gemini_native":
        return GeminiNativeTransport(cfg.api_key_env, cfg.base_url)
    base = cfg.base_url or GEMINI_OPENAI_BASE
    includes = cfg.completion_includes_thinking if isinstance(cfg, ModelConfig) else True
    return OpenAICompatTransport(base, cfg.api_key_env, completion_includes_thinking=includes)
