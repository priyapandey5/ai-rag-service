import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from pydantic import BaseModel, Field

from typing import Literal, Optional
from fastapi import UploadFile, File, Form, HTTPException
from app.ingestion.parser import parse_document_bytes
from app.nlp.tasks import (
    summarize_text,
    extract_ner,
    extract_facts,
    summarize_meeting,
    draft_response,
)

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

class NLPTaskRequest(BaseModel):
    task: Literal["summarize", "ner", "fact_extraction", "meeting_summary", "draft"]
    text: str
    max_sentences: int = 3
    top_k: int = 3    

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

@app.post("/ingest/file")
async def ingest_file(
    file: UploadFile = File(...),
    doc_id: Optional[str] = Form(None),
    ocr_lang: str = Form("eng+hin"),
):
    """Parse PDF, Image (OCR for English/Hindi), or TXT and ingest into RAG + KG."""
    raw_bytes = await file.read()
    try:
        parsed = parse_document_bytes(file.filename or "uploaded.txt", raw_bytes, ocr_lang=ocr_lang)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse file: {e}")

    if not parsed["text"]:
        raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded file.")

    final_doc_id = doc_id or (file.filename.rsplit(".", 1)[0] if file.filename else "uploaded_doc")

    # Existing /ingest logic ko reuse kar rahe hain
    ingest_req = IngestRequest(
        documents=[{"doc_id": final_doc_id, "content": parsed["text"]}]
    )
    ingest_result = ingest(ingest_req)  # agar aapke function ka naam ingest_documents hai toh wahi likhein

    return {
        "file_metadata": {
            "filename": parsed["filename"],
            "language": parsed["language"],
            "extraction_method": parsed["extraction_method"],
            "char_count": parsed["char_count"],
        },
        "ingest_result": ingest_result,
    }


@app.post("/nlp/process")
def process_nlp_task(req: NLPTaskRequest):
    """Run summarisation, NER, fact extraction, meeting summaries, or RAG-grounded drafting."""
    if req.task == "summarize":
        return {"task": req.task, "result": summarize_text(req.text, max_sentences=req.max_sentences)}

    if req.task == "ner":
        return {"task": req.task, "entities": extract_ner(req.text)}

    if req.task == "fact_extraction":
        return {"task": req.task, "facts": extract_facts(req.text)}

    if req.task == "meeting_summary":
        return {"task": req.task, "result": summarize_meeting(req.text)}

    if req.task == "draft":
        # Retriever se grounded context nikaal kar draft banana
        query_res = query(QueryRequest(query=req.text, top_k=req.top_k, mode="hybrid_rerank"))
        sources = query_res.get("sources", []) if isinstance(query_res, dict) else []
        return {
            "task": req.task,
            "draft": draft_response(req.text, sources),
            "sources": sources,
        }