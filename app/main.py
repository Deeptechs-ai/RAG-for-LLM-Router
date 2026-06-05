"""FastAPI service exposing the RAG-over-RezunateLLM pipeline."""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.config import get_settings
from app.rag import RagPipeline, _to_pii_result
from app.rezunate import PromptConfigError, RezunateService
from app.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    PiiResult,
    ProvidersResponse,
    QueryRequest,
    QueryResponse,
    ScanRequest,
)
from app.vectorstore import VectorStore

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Shared singletons, initialized on startup.
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Connecting to Weaviate at %s", settings.weaviate_url)
    store = VectorStore()
    rezunate = RezunateService()
    state["store"] = store
    state["rezunate"] = rezunate
    state["pipeline"] = RagPipeline(store, rezunate)
    logger.info(
        "Ready. Provider=%s model=%s hosted_features=%s",
        settings.gen_provider,
        settings.gen_model,
        rezunate.hosted_enabled,
    )
    try:
        yield
    finally:
        store.close()
        logger.info("Weaviate connection closed.")


app = FastAPI(
    title="RAG for LLM Router",
    description="A RAG service that exercises RezunateLLM (router/gateway + guardrails).",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    store: VectorStore = state["store"]
    rezunate: RezunateService = state["rezunate"]
    settings = get_settings()
    connected = store.is_ready()
    return HealthResponse(
        status="ok" if connected else "degraded",
        weaviate_connected=connected,
        collection=settings.collection_name,
        document_count=store.count() if connected else 0,
        cloud_guardrail_enabled=rezunate.cloud_guardrails_enabled,
        local_guardrail_enabled=rezunate.local_guardrails_enabled,
    )


@app.get("/providers", response_model=ProvidersResponse)
def providers() -> ProvidersResponse:
    rezunate: RezunateService = state["rezunate"]
    settings = get_settings()
    return ProvidersResponse(
        providers=rezunate.providers(),
        active_provider=settings.gen_provider,
        active_model=settings.gen_model,
    )


@app.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    store: VectorStore = state["store"]
    settings = get_settings()
    total_chunks = 0
    for doc in request.documents:
        total_chunks += store.add_text(doc.text, doc.source)
    return IngestResponse(
        ingested_chunks=total_chunks,
        collection=settings.collection_name,
        total_count=store.count(),
    )


@app.post("/scan", response_model=PiiResult)
def scan(request: ScanRequest) -> PiiResult:
    """Directly test the hosted (cloud) PII guardrail configured at rezunatellm.com.

    Bypasses retrieval, the LLM, and the local regex layer — this is purely the
    cloud `gateway.guardrails.scan` call, so you can see exactly what the cloud
    model detected and what action your dashboard config took.
    """
    rezunate: RezunateService = state["rezunate"]
    if not rezunate.cloud_guardrails_enabled:
        raise HTTPException(
            status_code=400,
            detail=(
                "Cloud guardrail disabled — set REZUNATE_LLM_API_KEY and "
                "USE_CLOUD_GUARDRAILS=true."
            ),
        )
    result = rezunate.scan(request.text)
    if result is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Cloud PII scan did not respond (timeout/error). The guardrail "
                "may be cold-starting; retry, or raise SCAN_TIMEOUT."
            ),
        )
    return _to_pii_result(result)


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    pipeline: RagPipeline = state["pipeline"]
    try:
        return pipeline.query(request.question, request.top_k)
    except PromptConfigError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - surface a clean 500 to the client
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
