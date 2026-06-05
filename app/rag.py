"""RAG pipeline orchestration.

A query flows through, in order:
  1. PII scan on the input question (hosted RezunateLLM guardrail)   -> may block
  2. embed + retrieve top-k chunks from Weaviate
  3. fetch the RAG system prompt (hosted prompt management)
  4. generate via the gateway (also runs SDK regex guardrails)       -> may block
  5. PII scan on the generated answer (hosted guardrail)             -> may redact/block
"""

import logging

from rezunate_llm_sdk.guardrails import GuardrailsError
from rezunate_llm_sdk.models import ScanResponse

from app.config import get_settings
from app.rezunate import RezunateService
from app.schemas import (
    ContextChunk,
    PiiEntity,
    PiiResult,
    QueryResponse,
    Usage,
)
from app.vectorstore import VectorStore

logger = logging.getLogger(__name__)


def _to_pii_result(scan: ScanResponse | None) -> PiiResult | None:
    if scan is None:
        return None
    return PiiResult(
        action=scan.action,
        blocked=scan.blocked,
        text=scan.text,
        entities=[
            PiiEntity(
                text=e.text, label=e.label, score=e.score, start=e.start, end=e.end
            )
            for e in scan.entities
        ],
    )


class RagPipeline:
    def __init__(self, store: VectorStore, rezunate: RezunateService) -> None:
        self.store = store
        self.rezunate = rezunate

    def query(self, question: str, top_k: int | None = None) -> QueryResponse:
        settings = get_settings()
        k = top_k or settings.top_k

        # 1. Cloud PII scan on the incoming question.
        input_scan = self.rezunate.scan(question)
        if input_scan and input_scan.blocked:
            return QueryResponse(
                answer=None,
                blocked=True,
                blocked_stage="input",
                blocked_detail="Question blocked by cloud PII guardrail.",
                pii_input=_to_pii_result(input_scan),
            )
        # Honor a `redact` action: the sanitized text is sent to the LLM provider
        # so detected PII never leaves for OpenAI. Retrieval, however, runs on the
        # ORIGINAL question — it is local (sentence-transformers), so no PII leaves
        # the machine, and redaction tokens would otherwise degrade the embedding.
        effective_question = (
            input_scan.text if (input_scan and input_scan.entities) else question
        )

        # 2. Retrieve (local embedding of the original question).
        contexts = self.store.search(question, k)
        context_text = "\n\n---\n\n".join(c["text"] for c in contexts)
        context_chunks = [ContextChunk(**c) for c in contexts]

        # 3. System prompt (hosted prompt management, with local fallback).
        system_prompt, prompt_source = self.rezunate.build_system_prompt(context_text)

        # 4. Generate (gateway also applies SDK regex guardrails).
        try:
            response = self.rezunate.chat(system_prompt, effective_question)
        except GuardrailsError as exc:
            return QueryResponse(
                answer=None,
                blocked=True,
                blocked_stage="local-guardrail",
                blocked_detail=f"Blocked by rule '{exc.rule_name}' on {exc.direction.name}.",
                prompt_source=prompt_source,
                pii_input=_to_pii_result(input_scan),
                contexts=context_chunks,
            )

        answer = response.choices[0].message.content if response.choices else None

        # 5. Cloud PII scan on the output (block, or redact in place).
        output_scan = self.rezunate.scan(answer) if answer else None
        blocked_output = bool(output_scan and output_scan.blocked)
        redacted_output = bool(
            output_scan and not output_scan.blocked and output_scan.entities
        )
        final_answer = (
            output_scan.text if (output_scan and output_scan.entities) else answer
        )

        return QueryResponse(
            answer=final_answer,
            blocked=blocked_output,
            blocked_stage="output" if blocked_output else None,
            blocked_detail=(
                "Answer blocked by cloud PII guardrail."
                if blocked_output
                else "Answer redacted by cloud PII guardrail."
                if redacted_output
                else None
            ),
            provider=settings.gen_provider,
            model=response.model,
            prompt_source=prompt_source,
            usage=Usage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                total_tokens=response.usage.total_tokens,
            ),
            pii_input=_to_pii_result(input_scan),
            pii_output=_to_pii_result(output_scan),
            contexts=context_chunks,
        )
