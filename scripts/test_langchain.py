"""Standalone test of the `langchain-rezunate` integration.

This does NOT touch the working RAG pipeline (app/). It reuses only the
read-only retrieval pieces (config, embeddings, vectorstore) and drives
generation/guardrails/prompts through the LangChain package instead.

Compatibility shim
------------------
`langchain_rezunate.chat_models` imports tool-calling symbols
(FunctionCall, ToolCall, ToolChoiceFunction, ToolChoiceOption) at module load,
but the installed rezunate-llm-sdk (0.1.1) does not ship them yet. We inject
minimal stand-ins into the SDK namespace BEFORE importing the package, purely so
it imports. Tool calling itself is not exercised here (RAG does not use it);
chat, prompt management, and guardrails are tested for real.

Run:
    uv run python -m scripts.test_langchain
"""

import logging

from pydantic import BaseModel

# --- Compatibility shim: must run before importing langchain_rezunate ---------
import rezunate_llm_sdk as _sdk


class FunctionCall(BaseModel):
    name: str = ""
    arguments: str = ""


class ToolCall(BaseModel):
    id: str = ""
    type: str = "function"
    function: FunctionCall


class ToolChoiceFunction(BaseModel):
    name: str


class ToolChoiceOption(BaseModel):
    type: str = "function"
    function: ToolChoiceFunction


for _name, _obj in {
    "FunctionCall": FunctionCall,
    "ToolCall": ToolCall,
    "ToolChoiceFunction": ToolChoiceFunction,
    "ToolChoiceOption": ToolChoiceOption,
}.items():
    if not hasattr(_sdk, _name):
        setattr(_sdk, _name, _obj)
# -----------------------------------------------------------------------------

from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

from langchain_rezunate import (  # noqa: E402
    ChatRezunate,
    RezunateGuardrailsMiddleware,
    chat_complete_runnable,
)
from rezunate_llm_sdk import load_guardrails  # noqa: E402
from rezunate_llm_sdk.guardrails import GuardrailsError  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.vectorstore import VectorStore  # noqa: E402

logging.basicConfig(level=logging.WARNING)
SETTINGS = get_settings()

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions for a retrieval-augmented "
    "application. Base your answer on the context below and do not add facts that "
    "are not supported by it. If the context contains relevant information, "
    "synthesize a clear, helpful answer from it. Only say you don't know if the "
    "context contains nothing relevant.\n\nContext:\n{context}"
)


def _rule(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def _make_llm() -> ChatRezunate:
    return ChatRezunate(
        provider=SETTINGS.gen_provider,
        model=SETTINGS.gen_model,
        api_key=SETTINGS.openai_api_key,
        temperature=SETTINGS.temperature,
        max_tokens=SETTINGS.max_tokens,
    )


def test_basic_invoke() -> None:
    _rule("TEST 1 — ChatRezunate.invoke() (gateway routing to OpenAI)")
    llm = _make_llm()
    resp = llm.invoke("Reply with exactly: RezunateLLM via LangChain works.")
    print("response   :", resp.content)
    print("metadata   :", resp.response_metadata)


def test_rag_with_chatrezunate() -> None:
    _rule("TEST 2 — RAG: existing Weaviate retrieval + ChatRezunate generation")
    store = VectorStore()
    try:
        question = "Summarize how to protect the confidentiality of PII according to NIST SP 800-122."
        chunks = store.search(question, SETTINGS.top_k)
        context = "\n\n---\n\n".join(c["text"] for c in chunks)
        print(f"retrieved  : {len(chunks)} chunks from Weaviate")

        llm = _make_llm()
        messages = [
            SystemMessage(content=SYSTEM_PROMPT.format(context=context)),
            HumanMessage(content=question),
        ]
        resp = llm.invoke(messages)
        print("answer     :", resp.content)
    finally:
        store.close()


def test_guardrails_middleware() -> None:
    _rule("TEST 3 — RezunateGuardrailsMiddleware (local regex, BLOCK on SSN)")
    llm = _make_llm()
    guarded = RezunateGuardrailsMiddleware(
        llm, guardrails_config=load_guardrails(SETTINGS.guardrails_file)
    )
    try:
        guarded.invoke("My SSN is 123-45-6789, summarize PII protection.")
        print("result     : NOT blocked (unexpected)")
    except GuardrailsError as exc:
        print(f"result     : BLOCKED as expected -> rule '{exc.rule_name}' "
              f"on {exc.direction.name}")


def test_chat_complete_runnable() -> None:
    _rule("TEST 4 — chat_complete_runnable (LCEL RunnableLambda)")
    runnable = chat_complete_runnable(
        provider=SETTINGS.gen_provider,
        model=SETTINGS.gen_model,
        api_key=SETTINGS.openai_api_key,
        max_tokens=SETTINGS.max_tokens,
    )
    resp = runnable.invoke("Name the document standard NIST SP 800-122 in one line.")
    print("response   :", resp.content)


def main() -> None:
    for test in (
        test_basic_invoke,
        test_rag_with_chatrezunate,
        test_guardrails_middleware,
        test_chat_complete_runnable,
    ):
        try:
            test()
        except Exception as exc:  # noqa: BLE001 - keep running the other tests
            print(f"  !! {test.__name__} failed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
