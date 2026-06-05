"""Pydantic request/response models for the HTTP API."""

from pydantic import BaseModel, Field


class DocumentIn(BaseModel):
    text: str
    source: str = "api"


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(..., min_length=1)


class IngestResponse(BaseModel):
    ingested_chunks: int
    collection: str
    total_count: int


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = None


class ScanRequest(BaseModel):
    """Direct test of the hosted (cloud) PII guardrail, bypassing RAG."""

    text: str = Field(..., min_length=1)


class ContextChunk(BaseModel):
    text: str
    source: str
    distance: float | None = None


class PiiEntity(BaseModel):
    text: str
    label: str
    score: float
    start: int
    end: int


class PiiResult(BaseModel):
    """Result of a server-side PII scan (None when the scan was unavailable)."""

    action: str
    blocked: bool
    entities: list[PiiEntity]
    text: str


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class QueryResponse(BaseModel):
    answer: str | None
    blocked: bool = False
    blocked_stage: str | None = None  # "input" | "output" | "local-guardrail"
    blocked_detail: str | None = None
    provider: str | None = None
    model: str | None = None
    prompt_source: str | None = None  # "hosted:<slug>" (strict mode: always hosted)
    usage: Usage | None = None
    pii_input: PiiResult | None = None
    pii_output: PiiResult | None = None
    contexts: list[ContextChunk] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    weaviate_connected: bool
    collection: str
    document_count: int
    cloud_guardrail_enabled: bool  # hosted PII scan (REZUNATE_LLM_API_KEY set)
    local_guardrail_enabled: bool  # SDK regex layer (guardrails.yaml)


class ProvidersResponse(BaseModel):
    providers: list[str]
    active_provider: str
    active_model: str
