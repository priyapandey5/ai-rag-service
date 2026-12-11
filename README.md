# Hybrid RAG & Source-Backed Knowledge Graph Microservice

A modular FastAPI service that turns hybrid retrieval, source-backed knowledge graphs, and LLM serving into reusable, verifiable product capabilities.

## Architecture

- **Hybrid Retrieval (`app/retrieval/`):** Batched `BAAI/bge-small-en-v1.5` dense embeddings in ChromaDB + sparse BM25 keyword search in SQLite FTS5, fused via Reciprocal Rank Fusion (RRF) and reranked with a configurable Cross-Encoder (`BAAI/bge-reranker-base` by default, or `cross-encoder/ms-marco-MiniLM-L-6-v2` for lightweight CPU runs).
- **Source-Backed Knowledge Graph (`app/graph/`):** Extracts `(subject, relation, object)` triples linked to `chunk_id` and `doc_id` so every graph edge traces back to exact text evidence. Supports **Neo4j** with automatic **NetworkX** fallback.
- **Serving & Caching (`app/generation/`):** OpenAI-compatible LLM client (drop-in ready for **vLLM**, Ollama, or hosted APIs via `LLM_BASE_URL`), SHA-256 LRU query cache, and offline extractive fallback.
- **Automated Checks (`app/evaluation/` & `eval/`):** Verifies that every inline `[chunk_id]` citation exists in retrieved context, tracks latency/token cost, and benchmarks all 4 retrieval modes (`vector`, `bm25`, `hybrid`, `hybrid_rerank`).
- **Fine-Tuning Pipeline (`training/`):** Standalone PyTorch + Hugging Face PEFT/LoRA + 4-bit `bitsandbytes` QLoRA script for domain adaptation.

## Quickstart (Local)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app
```

Open Swagger UI at `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`.

## Quickstart (Docker + Neo4j)

```bash
docker compose up --build
```

## API Endpoints

- `GET /health` — Service status, active KG backend (`neo4j` or `networkx`), and LLM mode.
- `POST /ingest` — Chunks documents, indexes into Chroma + SQLite FTS5, and populates source-backed KG triples.
- `POST /query` — Runs retrieval (`vector`, `bm25`, `hybrid`, or `hybrid_rerank`), pulls 1-hop KG context, generates a cited answer, and returns evidence verification + latency/cost metrics.

## Retrieval Benchmark (`python -m eval.run_eval`)

*Measured locally on CPU (`BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2`):*

| Mode | Recall@3 | MRR | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| `vector` | 1.00 | 0.90 | 63.3 |
| `bm25` | 1.00 | 1.00 | 56.0 |
| `hybrid` | 1.00 | 1.00 | 61.4 |
| `hybrid_rerank` | 1.00 | 1.00 | 151.3 |

*Takeaway: Hybrid RRF lifted MRR from 0.90 (vector-only) to 1.00 with negligible latency overhead; cross-encoder reranking adds ~90 ms on CPU, mitigated by the SHA-256 query cache (0.1 ms on cache hit).*