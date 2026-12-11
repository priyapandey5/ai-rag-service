import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.retrieval.hybrid import HybridRetriever
from app.graph.kg_store import SourceBackedKG
from app.generation.llm_client import LLMClient
from app.generation.cache import QueryCache
from app.evaluation.checks import verify_evidence, estimate_cost_usd

state: dict = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    state["retriever"] = HybridRetriever()
    state["kg"] = SourceBackedKG()
    state["llm"] = LLMClient()
    state["cache"] = QueryCache(max_size=256)
    yield
    state.clear()

app = FastAPI(
    title="Hybrid RAG & Source-Backed KG Service",
    version="1.0.0",
    lifespan=lifespan,
)

class DocumentInput(BaseModel):
    doc_id: str
    content: str

class IngestRequest(BaseModel):
    documents: list[DocumentInput]
    chunk_size: int = Field(default=400, ge=100, le=2000)
    overlap: int = Field(default=50, ge=0, le=400)

class QueryRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    mode: str = Field(default="hybrid_rerank", pattern="^(vector|bm25|hybrid|hybrid_rerank)$")
    use_cache: bool = True

def chunk_text(doc_id: str, text: str, chunk_size: int, overlap: int) -> list[dict]:
    words = text.split()
    chunks = []
    step = max(1, chunk_size - overlap)
    for idx, start in enumerate(range(0, len(words), step)):
        segment = " ".join(words[start : start + chunk_size]).strip()
        if segment:
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_c{idx}",
                    "doc_id": doc_id,
                    "content": segment,
                }
            )
    return chunks

@app.get("/health")
def health():
    kg: SourceBackedKG = state["kg"]
    return {
        "status": "ok",
        "kg_backend": "neo4j" if kg.driver else "networkx",
        "llm_mode": "llm" if state["llm"].enabled else "extractive_fallback",
    }

@app.post("/ingest")
def ingest(req: IngestRequest):
    t0 = time.perf_counter()
    all_chunks = []
    triples_added = 0

    for doc in req.documents:
        doc_chunks = chunk_text(doc.doc_id, doc.content, req.chunk_size, req.overlap)
        all_chunks.extend(doc_chunks)

    state["retriever"].index_chunks(all_chunks)
    for c in all_chunks:
        triples = state["kg"].extract_and_add(c["chunk_id"], c["doc_id"], c["content"])
        triples_added += len(triples)

    state["cache"].clear()
    return {
        "documents_ingested": len(req.documents),
        "chunks_indexed": len(all_chunks),
        "kg_triples_added": triples_added,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }

@app.post("/query")
def query(req: QueryRequest):
    t0 = time.perf_counter()
    cache: QueryCache = state["cache"]
    cache_key = cache.make_key(req.query, req.mode, req.top_k)

    if req.use_cache:
        cached = cache.get(cache_key)
        if cached:
            return {
                **cached,
                "cache_hit": True,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            }

    chunks = state["retriever"].search(req.query, top_k=req.top_k, mode=req.mode)
    kg_facts = state["kg"].query_context(req.query, limit=5)
    gen = state["llm"].generate(req.query, chunks, kg_facts)
    evidence = verify_evidence(gen["answer"], chunks, kg_facts)

    result = {
        "query": req.query,
        "mode": req.mode,
        "answer": gen["answer"],
        "sources": chunks,
        "kg_facts": kg_facts,
        "evidence_check": evidence,
        "usage": {
            "prompt_tokens": gen["prompt_tokens"],
            "completion_tokens": gen["completion_tokens"],
            "estimated_cost_usd": estimate_cost_usd(
                gen["prompt_tokens"], gen["completion_tokens"]
            ),
            "generation_mode": gen["mode"],
        },
        "cache_hit": False,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
    }
    cache.set(cache_key, result)
    return result