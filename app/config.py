"""Application settings.

`load_dotenv()` runs at import time and BEFORE the RezunateLLM SDK is first
imported anywhere. The SDK reads ``ROUTER_BASE_URL`` from the environment at
import time (rezunate_llm_sdk.constants), so the .env values must already be in
os.environ by then. Importing this module first guarantees that ordering.
"""

from functools import lru_cache

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Generation provider (routed through the RezunateLLM gateway) ---
    openai_api_key: str = ""
    gen_provider: str = "openai"
    gen_model: str = "gpt-4o"
    max_tokens: int = 600
    # Low temperature -> consistent, grounded RAG answers (default is 1.0).
    temperature: float = 0.2

    # --- RezunateLLM hosted features ---
    rezunate_llm_api_key: str = ""
    router_base_url: str = "https://rezunatellm.com"
    rag_prompt_slug: str = ""  # optional hosted prompt slug for the RAG system prompt
    rag_prompt_version: int | None = None

    # --- Weaviate Cloud (WCD) ---
    weaviate_url: str = ""
    weaviate_api_key: str = ""
    collection_name: str = "RagDocuments"

    # --- Embeddings (local sentence-transformers; free, no API key) ---
    embedding_model: str = "all-MiniLM-L6-v2"

    # --- Retrieval ---
    top_k: int = 4

    # --- Guardrails ---
    # Cloud, hosted ML PII scan (set False to test the local regex alone).
    use_cloud_guardrails: bool = True
    # SDK client-side regex layer (set False to test the cloud guardrail alone).
    use_local_guardrails: bool = True
    guardrails_file: str = "guardrails.yaml"
    # Timeout (seconds) for the hosted PII scan; raised above the SDK's 30s
    # default so the cloud endpoint's cold start doesn't trip a ReadTimeout.
    scan_timeout: int = 60


@lru_cache
def get_settings() -> Settings:
    return Settings()
