"""Compatibility smoke test: a handful of tiny calls that settle what the code assumed.

Run once by the owner with a real key (`bench smoke`, see README). It costs a few cents at most
and answers the questions that cannot be known without calling the provider:

  - does a plain chat call work, and does it report token usage?
  - does response_format json_object work (the judge relies on it)?
  - are thinking tokens reported, and are they inside or on top of the completion count?
  - does the embedding endpoint work and report usage?
  - does the model accept a raw PDF part (only for provider gemini_native)?
  - can the cost of every call be computed from the pricing file?

It writes results/compat-smoke.json. Nothing is silently fixed: the report says what to set in
the run config (json_object_mode, completion_includes_thinking). The same function runs in tests
against a fake transport, so the logic is tested with zero quota.
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

from tender_bench.llm.client import ModelClient, totals_from_calls
from tender_bench.llm.types import LLMError
from tender_bench.minipdf import text_pdf
from tender_bench.schemas import RunConfig


def _check(name: str, fn: Any) -> dict[str, Any]:
    t0 = time.perf_counter()
    out: dict[str, Any] = {"name": name, "ok": False}
    try:
        out.update(fn())
        out["ok"] = out.get("ok_override", True)
        out.pop("ok_override", None)
    except LLMError as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


def run_smoke(cfg: RunConfig, client: ModelClient) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    pricing = client.pricing
    billing = {cfg.model.id: cfg.model.billing, cfg.embedding.id: cfg.embedding.billing}

    def usage(calls: list) -> dict[str, Any]:
        d: dict[str, Any] = {
            "in_tok": sum(c.in_tok for c in calls),
            "out_tok": sum(c.out_tok for c in calls),
            "thinking_tok": sum(c.thinking_tok for c in calls),
            "tokens_estimated": any(c.tokens_estimated for c in calls),
            "adaptations": sorted({a for c in calls for a in c.adaptations}),
        }
        if pricing is not None:
            d["cost_usd_list"] = totals_from_calls(calls, pricing, billing).cost_usd_list
        return d

    def plain() -> dict[str, Any]:
        with client.track() as calls:
            r = client.chat(
                [{"role": "user", "content": "Reply with exactly the word: pong"}], temperature=0.0
            )
        u = usage(calls)
        return {
            "reply": r.text[:80],
            "finish_reason": r.finish_reason,
            **u,
            "ok_override": bool(r.text.strip()) and u["in_tok"] > 0 and not u["tokens_estimated"],
            "note": "usage must be reported by the provider, not estimated",
        }

    def json_mode() -> dict[str, Any]:
        with client.track() as calls:
            r = client.chat(
                [{"role": "user", "content": 'Return a JSON object: {"verdict": "correct"}'}],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        try:
            parsed = json.loads(r.text)
            valid = isinstance(parsed, dict)
        except ValueError:
            valid = False
        u = usage(calls)
        return {
            "reply": r.text[:120],
            "valid_json": valid,
            **u,
            "ok_override": valid,
            "advice": ("set json_object_mode: native" if valid else "set json_object_mode: prompt"),
        }

    def thinking() -> dict[str, Any]:
        with client.track() as calls:
            r = client.chat(
                [
                    {
                        "role": "user",
                        "content": "What is 17 multiplied by 23? Answer with the number only.",
                    }
                ],
                temperature=0.0,
            )
        u = usage(calls)
        return {
            "reply": r.text[:80],
            **u,
            "advice": (
                "thinking_tok is 0: the model did not think, or the provider hides it. If the "
                "billed output is larger than out_tok plus the visible reply, set "
                "completion_includes_thinking: false in the config and re-run this check."
            ),
        }

    def embed() -> dict[str, Any]:
        with client.track() as calls:
            r = client.embed(["earnest money deposit", "bid validity period"])
        u = usage(calls)
        dims = {len(v) for v in r.vectors}
        return {
            "vectors": len(r.vectors),
            "dims": sorted(dims),
            **u,
            "ok_override": len(r.vectors) == 2 and len(dims) == 1 and 0 not in dims,
        }

    def pdf_part() -> dict[str, Any]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "smoke.pdf"
            data = text_pdf(["The smoke test bid validity is 77 days."])
            p.write_bytes(data)
            from tender_bench.hashing import sha256_bytes

            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "file",
                            "mime_type": "application/pdf",
                            "path": str(p),
                            "sha256": sha256_bytes(data),
                        },
                        {
                            "type": "text",
                            "text": "What bid validity does the PDF state? Number only.",
                        },
                    ],
                }
            ]
            with client.track() as calls:
                r = client.chat(messages, temperature=0.0)
        u = usage(calls)
        return {"reply": r.text[:80], **u, "ok_override": "77" in r.text}

    checks.append(_check("chat_plain", plain))
    checks.append(_check("chat_json_object", json_mode))
    checks.append(_check("chat_thinking_usage", thinking))
    checks.append(_check("embedding", embed))
    if cfg.model.provider == "gemini_native":
        checks.append(_check("pdf_part", pdf_part))
    else:
        checks.append(
            {
                "name": "pdf_part",
                "ok": None,
                "skipped": "provider is not gemini_native: the raw-PDF reference arm cannot run",
            }
        )
    failed = [c["name"] for c in checks if c["ok"] is False]
    return {
        "model": cfg.model.model_dump(mode="json"),
        "embedding": cfg.embedding.model_dump(mode="json"),
        "pricing_sha256": pricing.sha256 if pricing else None,
        "mode": client.mode,
        "checks": checks,
        "all_ok": not failed,
        "failed": failed,
        "total_cost_usd_list": round(sum(c.get("cost_usd_list", 0.0) for c in checks), 6),
    }
