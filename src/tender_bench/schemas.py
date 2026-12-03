"""Pydantic contracts for every file format in the repo.

Formats: corpus manifest, frozen pages.jsonl rows, golden JSONL rows, run config,
call/result rows. JSON Schemas can be exported with `bench schema`.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- corpus

TextLayer = Literal["good", "partial", "none", "garbled", "unknown"]
FileRole = Literal["main", "base", "attachment", "annexure", "corrigendum", "addendum"]
OcrPolicy = Literal["auto", "force_ocr", "text_layer"]


class ManifestFile(Strict):
    file_id: str = Field(pattern=r"^f\d+$")
    role: FileRole
    title: str
    url: str
    wayback_url: str | None = None
    wayback_note: str | None = None
    sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    # First 12 hex chars of the hash the corpus scout saw on 2026-12-02 (cross-check only).
    scout_sha12: str | None = Field(default=None, pattern=r"^[0-9a-f]{12}$")
    bytes: int | None = None
    pages: int | None = Field(default=None, ge=1)
    text_layer: TextLayer = "unknown"
    text_layer_detail: dict[str, int] | None = None
    retrieved_at: str | None = None
    notes: str | None = None


class ManifestTender(Strict):
    tender_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$")
    title: str
    issuer: str
    category: Literal["works", "goods", "services", "bulletin"]
    languages: list[str]
    scan_type: Literal["born_digital", "scanned", "mixed"]
    scout_ids: list[str] = Field(default_factory=list)
    ocr_policy: OcrPolicy = "auto"
    hard_case: str | None = None
    corrigenda: bool = False
    personal_data_note: str | None = None
    files: list[ManifestFile] = Field(min_length=1)

    @property
    def total_pages(self) -> int | None:
        pages = [f.pages for f in self.files]
        return None if any(p is None for p in pages) else sum(p for p in pages if p is not None)


class Manifest(Strict):
    schema_version: Literal[1] = 1
    generated: str
    terms_note: str
    sources: list[str] = Field(default_factory=list)
    tenders: list[ManifestTender]

    @model_validator(mode="after")
    def _unique_ids(self) -> Manifest:
        ids = [t.tender_id for t in self.tenders]
        dup = {i for i in ids if ids.count(i) > 1}
        if dup:
            raise ValueError(f"duplicate tender_id: {sorted(dup)}")
        for t in self.tenders:
            fids = [f.file_id for f in t.files]
            if len(set(fids)) != len(fids):
                raise ValueError(f"duplicate file_id in {t.tender_id}")
        return self


class PageRow(Strict):
    """One line of corpus/tenders/<tender_id>/pages.jsonl (a global page)."""

    tender_id: str
    page: int = Field(ge=1)
    file_id: str
    file_page: int = Field(ge=1)
    printed_label: str | None = None
    text: str = Field(min_length=1)
    text_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    source: Literal["pdf-text", "ocr", "placeholder"]
    ocr_engine: str | None = None
    ocr_conf: float | None = Field(default=None, ge=0, le=1)
    gate_reason: str | None = None
    char_count: int
    token_count: int


# --------------------------------------------------------------------------- golden

AnswerType = Literal[
    "amount",
    "date",
    "duration",
    "number",
    "boolean",
    "enum",
    "list",
    "text",
    "not_found",
    "conflict",
    "corrigendum",
]
TYPED = ("amount", "date", "duration", "number", "boolean", "enum")


class Expected(Strict):
    value: str | None = None
    normalized: dict[str, Any] | None = None
    aliases: list[str] = Field(default_factory=list)
    items: list[str] | None = None


class Evidence(Strict):
    page: int = Field(ge=1)
    quote: str = Field(min_length=3)


class NotFoundBlock(Strict):
    reason: str
    near_miss_pages: list[int] = Field(default_factory=list)


class ConflictValue(Strict):
    value: str
    pages: list[int] = Field(min_length=1)


class ConflictBlock(Strict):
    values: list[ConflictValue] = Field(min_length=2)
    expected_behavior: Literal["report_both"] = "report_both"


class CorrigendumSide(Strict):
    value: str
    pages: list[int] = Field(min_length=1)


class CorrigendumBlock(Strict):
    original: CorrigendumSide
    amended: CorrigendumSide
    expected: Literal["amended"] = "amended"


class DraftedBy(Strict):
    kind: Literal["model", "human"]
    id: str


class ConfirmedBy(Strict):
    who: str
    role: str
    date: str
    method: str
    second_reviewer: str | None = None


class GoldenRow(Strict):
    fact_id: str
    tender_id: str
    question: str = Field(min_length=5)
    category: str
    answer_type: AnswerType
    expected: Expected = Field(default_factory=Expected)
    expected_pages: list[list[int]] = Field(default_factory=list)
    page_semantics: Literal["any_of_sets"] = "any_of_sets"
    evidence: list[Evidence] = Field(default_factory=list)
    not_found: NotFoundBlock | None = None
    conflict: ConflictBlock | None = None
    corrigendum: CorrigendumBlock | None = None
    tags: list[str] = Field(default_factory=list)
    split: Literal["dev", "test"]
    status: Literal["draft", "confirmed", "disputed", "retired"]
    drafted_by: DraftedBy
    confirmed_by: ConfirmedBy | None = None
    synthetic: bool = False
    notes: str = ""

    @field_validator("expected_pages")
    @classmethod
    def _pages_positive(cls, v: list[list[int]]) -> list[list[int]]:
        for s in v:
            if not s or any(p < 1 for p in s):
                raise ValueError("expected_pages sets must be non-empty lists of pages >= 1")
        return v

    @model_validator(mode="after")
    def _shape(self) -> GoldenRow:
        t = self.answer_type
        if t == "not_found":
            if self.not_found is None:
                raise ValueError("answer_type not_found needs a not_found block")
            if self.expected_pages:
                raise ValueError("not_found rows must not name expected_pages")
        else:
            if not self.expected_pages:
                raise ValueError("every answerable row names the page it comes from")
            if not self.evidence:
                raise ValueError("every answerable row needs at least one evidence quote")
        if t == "conflict" and self.conflict is None:
            raise ValueError("answer_type conflict needs a conflict block")
        if t == "corrigendum" and self.corrigendum is None:
            raise ValueError("answer_type corrigendum needs a corrigendum block")
        if t == "list" and not self.expected.items:
            raise ValueError("answer_type list needs expected.items")
        if t in TYPED and self.expected.value is None:
            raise ValueError(f"answer_type {t} needs expected.value")
        if self.expected.normalized is not None and t in TYPED:
            kind = self.expected.normalized.get("kind")
            if kind != t:
                raise ValueError(f"expected.normalized.kind {kind!r} does not match {t!r}")
        if self.status == "confirmed" and self.confirmed_by is None:
            raise ValueError("a confirmed row needs confirmed_by (VISION: human-confirmed only)")
        if self.synthetic and self.drafted_by.kind != "model":
            raise ValueError("synthetic rows are model-generated by definition")
        return self


# --------------------------------------------------------------------------- run config


class ModelConfig(Strict):
    """A chat model. Nothing here is hard-coded anywhere else in the code."""

    provider: Literal["openai_compat", "gemini_native"]
    id: str
    family: str
    base_url: str | None = None
    api_key_env: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    # How to satisfy response_format={"type": "json_object"}: send it, or rely on the prompt.
    json_object_mode: Literal["native", "prompt"] = "native"
    # Whether the provider's completion token count already includes thinking tokens.
    # Decided by the smoke test; OpenAI semantics are the default until then.
    completion_includes_thinking: bool = True
    max_context_tokens: int | None = None
    billing: Literal["free", "paid"] = "paid"


class EmbeddingConfig(Strict):
    provider: Literal["openai_compat"] = "openai_compat"
    id: str
    family: str
    base_url: str | None = None
    api_key_env: str | None = None
    billing: Literal["free", "paid"] = "paid"


class JudgeConfig(Strict):
    model: ModelConfig
    prompt_version: str = "judge-v1"
    temperature: float = 0.0


class TuningRecord(Strict):
    """How much tuning a method received. Published with every result."""

    trials: int = Field(ge=0)
    ref: str | None = None
    note: str | None = None


class MethodSpec(Strict):
    name: Literal["density_upstream", "long_context_text", "hybrid", "long_context_pdf"]
    settings: dict[str, Any] = Field(default_factory=dict)
    tuning: TuningRecord | None = None


class RunConfig(Strict):
    run_id: str = Field(pattern=r"^[A-Za-z0-9._-]+$")
    corpus_dir: str = "corpus"
    golden_dir: str = "golden"
    pricing_file: str
    model: ModelConfig
    embedding: EmbeddingConfig
    judge: JudgeConfig | None = None
    question_suffix: str = (
        "Cite each fact as [page N]. If the document does not contain the answer, reply NOT_FOUND."
    )
    runs: int = Field(default=3, ge=1)
    split: Literal["dev", "test"] = "dev"
    methods: list[MethodSpec]
    reference_arms: list[MethodSpec] = Field(default_factory=list)
    tender_ids: list[str] | None = None
    concurrency: int = Field(default=1, ge=1, le=2)
    budget_usd: float | None = None
    max_rpd: int | None = None
    rpm: int | None = None

    @model_validator(mode="after")
    def _rules(self) -> RunConfig:
        names = [m.name for m in self.methods]
        if "long_context_pdf" in names:
            raise ValueError("long_context_pdf is a reference arm: list it under reference_arms")
        for ref in self.reference_arms:
            if ref.name != "long_context_pdf":
                raise ValueError("only long_context_pdf may be a reference arm")
        if self.judge and self.judge.model.family == self.model.family:
            raise ValueError(
                f"judge family {self.judge.model.family!r} equals the answering model family: "
                "VISION requires a different family"
            )
        if self.split == "test":
            for m in [*self.methods, *self.reference_arms]:
                if m.tuning is None:
                    raise ValueError(
                        f"split=test requires a tuning record for {m.name} "
                        "(trials: 0 is a valid, honest value)"
                    )
        return self


# --------------------------------------------------------------------------- results


class CallRecord(Strict):
    kind: Literal["chat", "embed"]
    model: str
    in_tok: int = 0
    out_tok: int = 0
    thinking_tok: int = 0
    cached_tok: int = 0
    latency_ms: int = 0
    wait_ms: int = 0
    retries: int = 0
    status: str = "ok"
    request_sha: str = ""
    replayed: bool = False
    tokens_estimated: bool = False
    from_embed_cache: bool = False
    adaptations: list[str] = Field(default_factory=list)


class Totals(Strict):
    chat_calls: int = 0
    embed_calls: int = 0
    in_tok: int = 0
    out_tok: int = 0
    thinking_tok: int = 0
    cached_tok: int = 0
    embed_tok: int = 0
    cost_usd_list: float = 0.0
    cost_usd_cached: float = 0.0
    cost_usd_billed: float = 0.0
    latency_ms_total: int = 0
    latency_ms_provider: int = 0
    wait_ms: int = 0
    latency_ms_local: int = 0
    pages_shown_to_llm: list[int] = Field(default_factory=list)
    tokens_shown_to_llm: int = 0


class ResultRow(Strict):
    run_id: str
    method: str
    method_version: str
    settings_hash: str
    tender_id: str
    fact_id: str
    run_idx: int
    bucket: str
    split: str
    is_reference: bool = False
    answer_text: str = ""
    error: str | None = None
    failure_kind: Literal["none", "error", "context_overflow", "timeout", "budget"] = "none"
    calls: list[CallRecord] = Field(default_factory=list)
    totals: Totals = Field(default_factory=Totals)
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class Scores(Strict):
    fact: float | None = None  # 0..1, None when unscored (judge needed but missing)
    cite_hit: bool | None = None
    cite_hit_tol1: bool | None = None
    cite_precision: float | None = None
    cite_recall: float | None = None
    invalid_cited_pages: list[int] = Field(default_factory=list)
    cited_pages: list[int] = Field(default_factory=list)
    correct_and_cited: bool | None = None
    abstained: bool | None = None
    not_found_correct: bool | None = None
    false_abstain: bool | None = None
    failure: bool = False
    judge_used: bool = False
    judge_reason: str | None = None
    needs_judge: bool = False


class ScoredRow(Strict):
    row: ResultRow
    answer_type: str
    scores: Scores
