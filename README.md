# RAG for LLM Router

A FastAPI RAG service that **exercises [RezunateLLM](https://rezunatellm.com)** — an
LLM router/gateway with guardrails. Retrieval is local; **every LLM call, the system
prompt, and PII scanning go through RezunateLLM**, so a normal RAG query end-to-end
tests the gateway's routing, hosted prompt management, and PII guardrails.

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
[1] PII scan on question      → RezunateLLM hosted guardrail   (may block)
[2] retrieve top-k chunks     → Weaviate
[3] build RAG system prompt   → RezunateLLM prompt management   (or local fallback)
[4] generate answer           → RezunateLLM gateway → OpenAI gpt-4o
[5] PII scan on answer        → RezunateLLM hosted guardrail   (may redact/block)
```

> RezunateLLM's SDK only does chat completion — it has **no embeddings endpoint** —
> so the retrieval/embedding side uses a local model (free, no key).

## Setup

1. **Fill in `.env`** (copy from `.env.example`). Required:
   - `OPENAI_API_KEY` — provider key (generation is routed through the gateway to OpenAI)
   - `REZUNATE_LLM_API_KEY` — for hosted prompt management + PII scan
   - `WEAVIATE_URL` and `WEAVIATE_API_KEY` — your Weaviate Cloud cluster

2. **Install dependencies** (already pinned in `pyproject.toml` / `uv.lock`):
   ```bash
   uv sync
   ```

## Usage

**1. Put documents in `data/`** (`.pdf`, `.txt`, or `.md`). A sample
`data/acme_handbook.pdf` is included.

**2. Ingest** — extract → chunk → embed → store in Weaviate:
```bash
uv run python -m scripts.ingest
```

**3. Run the API:**
```bash
uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Open the interactive docs at http://localhost:8000/docs

**4. Query:**
```bash
curl -s http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question": "How many paid time off days do full-time employees get?"}' | jq
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET  | `/health`    | Weaviate connectivity, document count, hosted-features flag |
| GET  | `/providers` | Providers the gateway can route to + the active one |
| POST | `/ingest`    | Ingest raw documents passed as JSON (`{"documents": [{"text": "...", "source": "..."}]}`) |
| POST | `/query`     | RAG query through RezunateLLM |

## Testing the guardrails

There are **two independent guardrail layers**, and this app tests both:

| Layer | Feature | Driven by | Toggle |
|---|---|---|---|
| **Local (SDK)** | client-side regex | `guardrails.yaml` | `USE_LOCAL_GUARDRAILS` |
| **Cloud** | hosted ML PII detection | your rezunatellm.com dashboard | always on if `REZUNATE_LLM_API_KEY` set |

**Check which layers are active:**
```bash
curl -s http://localhost:8000/health | jq
# -> cloud_guardrail_enabled / local_guardrail_enabled
```

**Test the CLOUD guardrail directly** (bypasses RAG + the local regex):
```bash
curl -s http://localhost:8000/scan -H 'Content-Type: application/json' \
  -d '{"text": "My SSN is 123-45-6789 and email is a@b.com"}' | jq
# -> entities[], action (block/redact/flag), blocked, text  ← straight from rezunatellm.com
```

**Test the LOCAL (SDK) guardrail** — it fires during generation in `/query`:
```bash
curl -s http://localhost:8000/query -H 'Content-Type: application/json' \
  -d '{"question": "My SSN is 123-45-6789. How should PII be protected?"}' | jq
# -> blocked: true, blocked_stage: "local-guardrail"
```

**Isolate the cloud guardrail** in `/query`: set `USE_LOCAL_GUARDRAILS=false` in
`.env` and restart — now the local regex won't pre-empt, so the cloud scan
result (`pii_input` / `pii_output`) is what blocks/redacts.

> The cloud scan can cold-start slowly; `SCAN_TIMEOUT` (default 60s) controls how
> long to wait. If it still times out, `/query` degrades gracefully (returns the
> answer with `pii_*: null`) and `/scan` returns `503`.

## Hosted prompt management (required — strict mode)

`RAG_PROMPT_SLUG` **must** be set to a prompt you've created in the RezunateLLM
dashboard whose template contains a `{{context}}` variable. The pipeline fetches
and renders it via `gateway.get_prompt(...)` on every query. There is **no
built-in fallback**: if the slug is unset, the key is missing, or the fetch
fails, `/query` returns **HTTP 502** with a clear message. Each successful
response reports `prompt_source: "hosted:<slug>"` so you can confirm the hosted
prompt was used.

## Project layout

```
app/
  config.py        settings (.env) + dotenv bootstrap for the SDK
  loader.py        PyMuPDF PDF extraction + .txt/.md loading
  chunking.py      LangChain RecursiveCharacterTextSplitter
  embeddings.py    local sentence-transformers embeddings
  vectorstore.py   Weaviate Cloud connect / ingest / search
  rezunate.py      RezunateLLM Gateway wrapper (chat, prompt, PII scan)
  rag.py           pipeline orchestration
  main.py          FastAPI app + endpoints
scripts/ingest.py  bulk-ingest documents from data/
data/              your source documents
guardrails.yaml    local regex PII rules
```
