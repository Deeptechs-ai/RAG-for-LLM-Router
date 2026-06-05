# RAG for LLM Router

A FastAPI RAG service that **exercises [RezunateLLM](https://rezunatellm.com)** — an
LLM router/gateway with guardrails. Retrieval runs locally; **every LLM call, the
system prompt, and PII scanning go through RezunateLLM**, so a normal RAG query
end-to-end tests the gateway's routing, hosted prompt management, and PII guardrails.

## Architecture

```
PDF/TXT (data/)
   │  PyMuPDF extract + LangChain split
   ▼
local embeddings (sentence-transformers, all-MiniLM-L6-v2)
   │
   ▼
Weaviate Cloud  ◄── /ingest
   │
   ▼  /query
[1] CLOUD PII scan on question  → RezunateLLM hosted guardrail   (block / redact)
[2] retrieve top-k chunks       → Weaviate (uses the original question, local)
[3] fetch RAG system prompt     → RezunateLLM prompt management  (strict, by slug)
[4] generate answer             → RezunateLLM gateway → OpenAI gpt-4o
                                   (LOCAL regex guardrails also run here)
[5] CLOUD PII scan on answer     → RezunateLLM hosted guardrail  (block / redact)
```

> RezunateLLM's SDK only does chat completion — it has **no embeddings endpoint** —
> so the retrieval/embedding side uses a local model (free, no key).

## Setup

1. **Fill in `.env`** (copy from `.env.example`). Required:
   - `OPENAI_API_KEY` — provider key (generation is routed through the gateway to OpenAI)
   - `REZUNATE_LLM_API_KEY` — for hosted prompt management + cloud PII scan
   - `WEAVIATE_URL` and `WEAVIATE_API_KEY` — your Weaviate Cloud cluster
   - `RAG_PROMPT_SLUG` — slug of a hosted prompt (see [Prompt management](#3-prompt-management-strict))

2. **Install dependencies** (pinned in `pyproject.toml` / `uv.lock`):
   ```bash
   uv sync
   ```

## Usage

**1. Put documents in `data/`** (`.pdf`, `.txt`, or `.md`). A sample
`sp800-122.pdf` (NIST *Guide to Protecting PII*) is included.

**2. Ingest** — extract → chunk → embed → store in Weaviate:
```bash
uv run python -m scripts.ingest
```

**3. Run the API:**
```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Interactive docs: http://localhost:8000/docs

**4. Query:**
```bash
curl -s http://localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "Summarize how to protect the confidentiality of PII."}' | jq
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | `/health`    | Weaviate status, document count, `cloud_guardrail_enabled` / `local_guardrail_enabled` |
| GET  | `/providers` | Providers the gateway can route to + the active one |
| POST | `/ingest`    | Ingest documents passed as JSON (`{"documents": [{"text": "...", "source": "..."}]}`) |
| POST | `/scan`      | Test the **cloud** PII guardrail in isolation (no retrieval, no LLM) |
| POST | `/query`     | Full RAG query through RezunateLLM (guardrails + hosted prompt) |

---

# How we test RezunateLLM

Start the server, then run the commands below in a second terminal. (Paste only the
`curl`/`uv` lines — not the `#` comments — to avoid shell quoting errors.)

## 1. Cloud PII guardrails (paid — hosted ML detection)

Driven by your **rezunatellm.com dashboard** (entity types + action). Test it in
isolation with `/scan`:

```bash
curl -s http://localhost:8000/scan -H 'Content-Type: application/json' \
  -d '{"text": "My name is John Smith, email john.smith@example.com"}' | jq
```
Look for: `entities[]` (what it detected), `action` (block/redact/flag),
and `text` (PII replaced with `[PERSON_NAME]`, `[EMAIL_ADDRESS]`, …).

> Cold-starts can be slow; `SCAN_TIMEOUT` (default 60s) controls the wait. If it
> times out, `/query` degrades gracefully (`pii_*: null`) and `/scan` returns `503`
> — just retry.

## 2. Local regex guardrails (free — SDK client-side)

The SDK ships no rules; you write them in `guardrails.yaml`. They run during
generation in `/query`:

```bash
curl -s http://localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "My SSN is 123-45-6789. How should PII be protected?"}' | jq '{blocked, blocked_stage, blocked_detail}'
```
Look for: `blocked: true`, `blocked_stage: "local-guardrail"` — the SSN was stopped
before reaching OpenAI.

**Isolate either layer** with the toggles in `.env` (restart after changing):
- `USE_LOCAL_GUARDRAILS=false` → test the **cloud** guardrail alone.
- `USE_CLOUD_GUARDRAILS=false` → test the **local** guardrail alone.

## 3. Prompt management (strict)

The RAG system prompt is fetched from RezunateLLM by slug — **no built-in fallback**.

**Dashboard setup (one time):**
1. In the rezunatellm.com dashboard, create a prompt whose template contains the
   variable `{{context}}` (declare one input variable: `context`).
2. Copy its **slug** and set it in `.env`: `RAG_PROMPT_SLUG=<your-slug>`, then restart.

**Test it:**
```bash
curl -s http://localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "Summarize how to protect the confidentiality of PII."}' | jq '{prompt_source, answer}'
```
Look for: `prompt_source: "hosted:<your-slug>"` — proof the hosted prompt was used.
If the slug is missing or the fetch fails, `/query` returns **HTTP 502** (strict mode).

## 4. LangChain integration (`langchain-rezunate`)

The same gateway wrapped for LangChain. A standalone script tests it **without
touching the RAG pipeline** (it reuses retrieval read-only):

```bash
uv run python -m scripts.test_langchain
```
Runs four checks and prints each:
1. `ChatRezunate.invoke()` — chat routing → OpenAI
2. retrieval + `ChatRezunate` — a real RAG answer from Weaviate chunks
3. `RezunateGuardrailsMiddleware` — local regex blocks an SSN
4. `chat_complete_runnable` — the LCEL runnable form

> **Compatibility shim:** `langchain-rezunate` imports tool-calling classes that the
> installed SDK (0.1.1) doesn't ship yet, so the script injects minimal stand-ins
> before importing the package. Chat, RAG, and guardrails are tested for real; tool
> calling is not exercised. The package also does **not** wrap the cloud PII scan.

---

## Configuration reference (`.env`)

| Variable | Purpose |
|---|---|
| `OPENAI_API_KEY` | Provider key (generation routed through the gateway) |
| `GEN_MODEL` / `TEMPERATURE` / `MAX_TOKENS` | Generation settings (default `gpt-4o`, `0.2`, `600`) |
| `REZUNATE_LLM_API_KEY` | Hosted prompt management + cloud PII scan |
| `RAG_PROMPT_SLUG` | Hosted prompt slug (**required**, strict mode) |
| `WEAVIATE_URL` / `WEAVIATE_API_KEY` | Weaviate Cloud cluster |
| `TOP_K` | Chunks retrieved per query (default 6) |
| `USE_CLOUD_GUARDRAILS` / `USE_LOCAL_GUARDRAILS` | Toggle each guardrail layer |
| `SCAN_TIMEOUT` | Cloud PII scan timeout, seconds (default 60) |

## Project layout

```
app/
  config.py        settings (.env) + dotenv bootstrap for the SDK
  loader.py        PyMuPDF PDF extraction + .txt/.md loading
  chunking.py      LangChain RecursiveCharacterTextSplitter
  embeddings.py    local sentence-transformers embeddings
  vectorstore.py   Weaviate Cloud connect / ingest / search
  rezunate.py      RezunateLLM Gateway wrapper (chat, hosted prompt, cloud PII scan)
  rag.py           pipeline orchestration
  main.py          FastAPI app + endpoints (/health /providers /ingest /scan /query)
scripts/
  ingest.py        bulk-ingest documents from data/
  test_langchain.py  standalone test of the langchain-rezunate integration
data/              source documents (sample: sp800-122.pdf)
guardrails.yaml    local regex PII rules (free layer)
```
