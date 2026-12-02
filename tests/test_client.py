from __future__ import annotations

from pathlib import Path

import pytest

from tender_bench.llm.client import (
    ModelClient,
    ModelMismatch,
    OpenAIShim,
    RateLimiter,
    SpendGuard,
    totals_from_calls,
)
from tender_bench.llm.pricing import Pricing
from tender_bench.llm.types import (
    BudgetExceeded,
    ChatResponse,
    RawUsage,
    ReplayMiss,
    SpendRefused,
    TransientError,
)
from tender_bench.schemas import EmbeddingConfig, ModelConfig
from tests.fakes import FakeTransport

PRICING = "pricing/gemini-2026-12-02.yaml"
CHAT = ModelConfig(id="gemini-3.1-flash-lite", family="gemini", provider="openai_compat")
EMB = EmbeddingConfig(id="gemini-embedding-001", family="gemini")
MSGS = [{"role": "user", "content": "hi"}]


def _live(tmp_path, transport, monkeypatch, cfg=CHAT, budget=1.0):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    return ModelClient(
        chat_cfg=cfg,
        embed_cfg=EMB,
        chat_transport=transport,
        embed_transport=transport,
        mode="record",
        cassette_path=tmp_path / "c.jsonl",
        pricing=Pricing.load(PRICING),
        guard=SpendGuard(allow_spend=True, budget_usd=budget),
        sleep=lambda s: None,
    )


def test_live_refused_inside_pytest(tmp_path):
    with pytest.raises(SpendRefused, match="pytest"):
        ModelClient(
            chat_cfg=CHAT,
            chat_transport=FakeTransport(),
            mode="record",
            cassette_path=tmp_path / "c.jsonl",
            pricing=Pricing.load(PRICING),
            guard=SpendGuard(allow_spend=True, budget_usd=1.0),
        )


def test_live_needs_explicit_spend_flag(monkeypatch, tmp_path):
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    with pytest.raises(SpendRefused, match="allow-spend"):
        ModelClient(
            chat_cfg=CHAT,
            chat_transport=FakeTransport(),
            mode="record",
            cassette_path=tmp_path / "c.jsonl",
            pricing=Pricing.load(PRICING),
        )


def test_record_then_replay_roundtrip(tmp_path, monkeypatch):
    ft = FakeTransport([ChatResponse("hello", RawUsage(100, 20, 5, 0, True), "stop")])
    c = _live(tmp_path, ft, monkeypatch)
    r = c.chat(MSGS, temperature=0.0)
    assert r.text == "hello"
    assert (r.call.in_tok, r.call.out_tok, r.call.thinking_tok) == (100, 15, 5)
    replay = ModelClient(chat_cfg=CHAT, mode="replay", cassette_path=tmp_path / "c.jsonl")
    r2 = replay.chat(MSGS, temperature=0.0)
    assert r2.text == "hello" and r2.call.replayed
    with pytest.raises(ReplayMiss):
        replay.chat(MSGS, temperature=0.0)
    with pytest.raises(ReplayMiss):
        replay.chat([{"role": "user", "content": "other"}], temperature=0.0)


def test_retry_records_wait_and_retries(tmp_path, monkeypatch):
    ft = FakeTransport(
        [TransientError("429", status=429, retry_after=2.0), ChatResponse("ok", RawUsage(1, 1))]
    )
    c = _live(tmp_path, ft, monkeypatch)
    r = c.chat(MSGS)
    assert r.call.retries == 1 and r.call.wait_ms >= 2000


def test_model_mismatch_refused(tmp_path, monkeypatch):
    c = _live(tmp_path, FakeTransport(), monkeypatch)
    with pytest.raises(ModelMismatch):
        c.chat(MSGS, model="some-bigger-model")


def test_json_object_adaptation_and_fence_strip(tmp_path, monkeypatch):
    cfg = CHAT.model_copy(update={"json_object_mode": "prompt"})
    ft = FakeTransport([ChatResponse('```json\n{"a": 1}\n```', RawUsage(1, 1))])
    c = _live(tmp_path, ft, monkeypatch, cfg=cfg)
    r = c.chat(MSGS, response_format={"type": "json_object"})
    assert r.text == '{"a": 1}'
    assert set(r.call.adaptations) == {"json_object_not_sent", "code_fence_stripped"}
    assert ft.chat_requests[0].response_format is None


def test_embed_cache_saves_calls_but_keeps_tokens(tmp_path, monkeypatch):
    ft = FakeTransport()
    c = _live(tmp_path, ft, monkeypatch)
    a = c.embed(["alpha beta", "gamma"])
    b = c.embed(["alpha beta", "gamma"])
    assert len(ft.embed_requests) == 1
    assert b.call.from_embed_cache and b.call.in_tok == a.call.in_tok > 0
    assert a.vectors == b.vectors


def test_budget_stops_calls(tmp_path, monkeypatch):
    ft = FakeTransport(lambda req: ChatResponse("x", RawUsage(4_000_000, 10)))
    c = _live(tmp_path, ft, monkeypatch)
    c.chat(MSGS)
    with pytest.raises(BudgetExceeded):
        c.chat([{"role": "user", "content": "again"}])


def test_rate_limiter_rpm_sleeps():
    t = {"now": 0.0}
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        t["now"] += s

    lim = RateLimiter(rpm=2, sleep=sleep, clock=lambda: t["now"])
    lim.acquire()
    lim.acquire()
    waited = lim.acquire()
    assert waited > 59 and slept


def test_rate_limiter_daily_cap(tmp_path):
    lim = RateLimiter(max_rpd=1, state_path=tmp_path / "rpd.json")
    lim.acquire()
    with pytest.raises(BudgetExceeded, match="daily request allowance"):
        lim.acquire()


def test_track_collects_calls_per_block(tmp_path, monkeypatch):
    c = _live(tmp_path, FakeTransport(), monkeypatch)
    with c.track() as calls:
        c.chat(MSGS)
        c.embed(["x"])
    c.chat([{"role": "user", "content": "outside"}])
    assert [x.kind for x in calls] == ["chat", "embed"]
    assert len(c.calls) == 3


def test_shim_and_totals(tmp_path, monkeypatch):
    c = _live(tmp_path, FakeTransport(), monkeypatch)
    shim = OpenAIShim(c)
    out = shim.chat.completions.create(model=CHAT.id, messages=MSGS, temperature=0)
    assert out.choices[0].message.content == "ok" and out.usage.prompt_tokens == 10
    emb = shim.embeddings.create(model=EMB.id, input=["a b", "c"])
    assert len(emb.data) == 2
    t = totals_from_calls(c.calls, Pricing.load(PRICING), {CHAT.id: "free", EMB.id: "free"})
    assert t.cost_usd_list > 0 and t.cost_usd_billed == 0


def test_replay_requires_cassette():
    with pytest.raises(ValueError):
        ModelClient(chat_cfg=CHAT, mode="replay")
    assert Path(PRICING).exists()
