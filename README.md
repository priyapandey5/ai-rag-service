# Hybrid RAG, Source-Backed Knowledge Graph & Multilingual NLP Microservice

A modular FastAPI microservice built to turn hybrid retrieval, source-backed knowledge graphs, multilingual document processing, and LLM serving into reliable, reusable product capabilities.

## Architecture & Capabilities

- **Hybrid Retrieval & Reranking (`app/retrieval/`):** Batched `BAAI/bge-small-en-v1.5` dense embeddings in **ChromaDB** + sparse BM25 keyword search in **SQLite FTS5**, fused via **Reciprocal Rank Fusion (RRF)** and reranked with a configurable Cross-Encoder (`BAAI/bge-reranker-base` / `cross-encoder/ms-marco-MiniLM-L-6-v2`).
- **Source-Backed Knowledge Graph (`app/graph/`):** Extracts `(subject, relation, object)` triples linked directly to `chunk_id` and `doc_id` so every graph edge traces back to exact text evidence. Supports **Neo4j** with automatic **NetworkX** fallback.
- **English & Hindi Document Parsing + OCR (`app/ingestion/`):** Parses `.pdf`, `.txt`, and image files (`.png`, `.jpg`, `.jpeg`, `.tiff`, `.webp`) with `pypdf` and `pytesseract` (`eng+hin`), automatic script-based language detection (`en`, `hi`, `hi-en`), and direct ingestion into the RAG + KG pipeline.
- **NLP Task Automation (`app/nlp/`):** Unified endpoint supporting **Summarisation**, **NER**, **Fact Extraction**, **Meeting Summaries** (decisions & action items), and **RAG-grounded Drafting** with inline citations.
- **Serving & Caching (`app/generation/`):** OpenAI-compatible LLM client (drop-in ready for **vLLM**, Ollama, or hosted APIs via `LLM_BASE_URL`), SHA-256 LRU query cache, and offline extractive fallback.
- **Automated Checks & Evaluation (`app/evaluation/`, `eval/`, `tests/`):** Verifies that every inline `[chunk_id]` citation exists in retrieved context, tracks latency/token cost, benchmarks all 4 retrieval modes, and includes a `pytest` suite.
- **Fine-Tuning Pipeline (`training/`):** Standalone PyTorch + Hugging Face **PEFT/LoRA** + 4-bit `bitsandbytes` QLoRA training script for domain adaptation.

## Project Structure

```text
ai-rag-service/
├── app/
│   ├── evaluation/     # Citation/evidence verification & token cost estimation
│   ├── generation/     # vLLM/OpenAI-compatible client & SHA-256 LRU query cache
│   ├── graph/          # Source-backed KG (Neo4j + NetworkX fallback)
│   ├── ingestion/      # English/Hindi PDF, text, and OCR parser
│   ├── nlp/            # Summarisation, NER, fact extraction, meeting summary, drafting
│   ├── retrieval/      # ChromaDB dense + SQLite FTS5 BM25 + RRF + Cross-Encoder
│   ├── config.py       # Environment-driven configuration
│   └── main.py         # FastAPI application & endpoints
├── eval/
│   └── run_eval.py     # 4-mode retrieval benchmark (Recall@3, MRR, latency)
├── tests/
│   └── test_api.py     # Automated pytest API & evidence-verification suite
├── training/
│   └── finetune_lora.py # PyTorch + HF PEFT/LoRA + 4-bit QLoRA pipeline
├── Dockerfile
├── docker-compose.yml  # FastAPI + Neo4j stack
└── requirements.txt
```

## Quickstart (Local)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app
```

Open Swagger UI at `http://127.0.0.1:8000/docs`.

## Quickstart (Docker + Neo4j)

```bash
docker compose up --build
```

## API Endpoints

- `GET /health` — Service status, active KG backend (`neo4j` or `networkx`), and LLM mode.
- `POST /ingest` — Chunks raw documents, indexes into ChromaDB + SQLite FTS5, and populates source-backed KG triples.
- `POST /ingest/file` — Uploads `.pdf`, `.txt`, or image files (English/Hindi OCR via `eng+hin`), detects language, and ingests into RAG + KG.
- `POST /query` — Runs retrieval (`vector`, `bm25`, `hybrid`, or `hybrid_rerank`), pulls 1-hop KG context, generates a cited answer, and returns evidence verification + latency/cost metrics.
- `POST /nlp/process` — Runs `summarize`, `ner`, `fact_extraction`, `meeting_summary`, or RAG-grounded `draft` tasks.

## Testing & Evaluation

Run the automated test suite:
```powershell
python -m pytest -v
```

Run the 4-mode retrieval benchmark:
```powershell
python -m eval.run_eval
```

### Retrieval Benchmark Results

*Measured locally on CPU (`BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`):*

| Mode | Recall@3 | MRR | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `vector` | 1.00 | 0.90 | 63.3 |
| `bm25` | 1.00 | 1.00 | 56.0 |
| `hybrid` | 1.00 | 1.00 | 61.4 |
| `hybrid_rerank` | 1.00 | 1.00 | 151.3 |

*Takeaway: Hybrid RRF lifted MRR from 0.90 (vector-only) to 1.00 with negligible latency overhead; cross-encoder reranking adds ~90 ms on CPU, mitigated by the SHA-256 query cache (0.1 ms on cache hit).*

## Production Extensions

- **Multilingual Embeddings & Reranking:** Set `EMBEDDING_MODEL=BAAI/bge-m3` and `RERANKER_MODEL=BAAI/bge-reranker-v2-m3` in `.env` for full cross-lingual English/Hindi semantic search.
- **GPU Serving:** Point `LLM_BASE_URL` to a running **vLLM** server for continuous batching and AWQ/FP8 quantized inference.
- **Persistent Telemetry:** Store `/query` audit logs, latency metrics, and document metadata in **MongoDB**.