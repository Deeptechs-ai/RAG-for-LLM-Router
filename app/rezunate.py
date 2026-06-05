"""Thin wrapper around the RezunateLLM SDK Gateway.

This is the component under test: it exercises three RezunateLLM surfaces —
  1. chat completion routing (gateway.chat_complete -> a provider, OpenAI here),
  2. hosted prompt management (gateway.get_prompt),
  3. hosted server-side PII scanning (gateway.guardrails.scan),
plus the SDK's free client-side regex guardrails applied on every chat call.

`app.config` is imported first so its load_dotenv() runs before the SDK reads
ROUTER_BASE_URL from the environment at import time.
"""

import logging
import os

from app.config import get_settings

from rezunate_llm_sdk import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Gateway,
    Message,
    load_guardrails,
)
from rezunate_llm_sdk.client import RouterClient
from rezunate_llm_sdk.models import ScanResponse

logger = logging.getLogger(__name__)


class PromptConfigError(RuntimeError):
    """Raised when the hosted RAG prompt cannot be used (strict, no built-in fallback)."""


class RezunateService:
    def __init__(self) -> None:
        settings = get_settings()
        self._settings = settings

        # SDK client-side regex layer (guardrails.yaml). Toggle off via
        # USE_LOCAL_GUARDRAILS=false to test the cloud guardrail in isolation.
        guardrails_config = None
        if settings.use_local_guardrails and os.path.exists(settings.guardrails_file):
            guardrails_config = load_guardrails(settings.guardrails_file)
            logger.info("Loaded local guardrails from %s", settings.guardrails_file)
        self.local_guardrails_enabled = guardrails_config is not None

        self.hosted_enabled = bool(settings.rezunate_llm_api_key)
        # Cloud PII scan is on only when a key is present AND the toggle is set.
        self.cloud_guardrails_enabled = (
            self.hosted_enabled and settings.use_cloud_guardrails
        )
        self.gateway = Gateway(
            default_provider=settings.gen_provider,
            default_api_key=settings.openai_api_key,
            guardrails_config=guardrails_config,
            REZUNATE_LLM_API_KEY=settings.rezunate_llm_api_key or None,
        )

        # Pre-create the router client with a longer timeout so the hosted PII
        # endpoint's cold start doesn't trip the SDK's 30s default.
        if self.hosted_enabled:
            self.gateway._client = RouterClient(
                api_key=settings.rezunate_llm_api_key,
                timeout=settings.scan_timeout,
            )

    def scan(self, text: str) -> ScanResponse | None:
        """Server-side PII scan. Returns None if hosted features are unavailable.

        The scan is supplementary, so ANY failure (incl. a raw requests
        ReadTimeout that the SDK does not wrap as RouterAPIError) degrades to
        None rather than failing the query.
        """
        if not self.cloud_guardrails_enabled or not text:
            return None
        try:
            return self.gateway.guardrails.scan(text)
        except Exception as exc:  # noqa: BLE001 - never fail the query on a flaky scan
            logger.warning("PII scan unavailable (%s): %s", type(exc).__name__, exc)
            return None

    def build_system_prompt(self, context: str) -> tuple[str, str]:
        """Fetch the RAG system prompt from hosted prompt management (strict).

        There is no built-in fallback: a missing slug, missing key, or failed
        fetch raises PromptConfigError so the failure is loud and explicit.

        Returns (system_prompt, source) where source is "hosted:<slug>".
        """
        slug = self._settings.rag_prompt_slug
        if not slug:
            raise PromptConfigError(
                "RAG_PROMPT_SLUG is not set. A hosted prompt is required "
                "(strict mode, no built-in fallback)."
            )
        if not self.hosted_enabled:
            raise PromptConfigError(
                "REZUNATE_LLM_API_KEY is required to fetch the hosted prompt "
                f"'{slug}'."
            )
        try:
            prompt = self.gateway.get_prompt(
                slug_id=slug,
                variables={"context": context},
                version=self._settings.rag_prompt_version,
            )
        except Exception as exc:
            raise PromptConfigError(
                f"Failed to fetch hosted prompt '{slug}': {exc}"
            ) from exc
        return prompt, f"hosted:{slug}"

    def chat(self, system_prompt: str, question: str) -> ChatCompletionResponse:
        """Generate an answer through the gateway (routed to the configured provider).

        Local regex guardrails (if configured) are applied by the gateway to both
        the messages and the response, and raise GuardrailsError on a block rule.
        """
        request = ChatCompletionRequest(
            model=self._settings.gen_model,
            messages=[
                Message(role="system", content=system_prompt),
                Message(role="user", content=question),
            ],
            max_tokens=self._settings.max_tokens,
            temperature=self._settings.temperature,
        )
        return self.gateway.chat_complete(request)

    def providers(self) -> list[str]:
        return [p.value for p in self.gateway.providers]
