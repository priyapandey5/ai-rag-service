import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.evaluation.checks import verify_evidence


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["kg_backend"] in {"neo4j", "networkx"}


def test_ingest_and_query_with_cache(client):
    ingest_payload = {
        "documents": [
            {
                "doc_id": "test_vllm",
                "content": "vLLM uses PagedAttention for KV cache memory management and supports continuous batching.",
            },
            {
                "doc_id": "test_rag",
                "content": "Hybrid Search combines Chroma dense vectors with SQLite FTS5 BM25 via Reciprocal Rank Fusion.",
            },
        ]
    }
    ingest_res = client.post("/ingest", json=ingest_payload)
    assert ingest_res.status_code == 200
    ingest_data = ingest_res.json()
    assert ingest_data["documents_ingested"] == 2
    assert ingest_data["chunks_indexed"] >= 2

    query_payload = {
        "query": "What does vLLM use for KV cache memory?",
        "top_k": 2,
        "mode": "hybrid_rerank",
        "use_cache": True,
    }

    # First call (cache miss)
    res1 = client.post("/query", json=query_payload)
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["cache_hit"] is False
    assert d1["evidence_check"]["evidence_verified"] is True
    assert d1["sources"][0]["doc_id"] == "test_vllm"

    # Second call (cache hit)
    res2 = client.post("/query", json=query_payload)
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["cache_hit"] is True


def test_evidence_verifier_catches_invalid_citation():
    chunks = [{"chunk_id": "doc1_c0", "doc_id": "doc1", "content": "Sample text"}]
    valid = verify_evidence("Answer grounded in [doc1_c0].", chunks, [])
    invalid = verify_evidence("Hallucinated citation [fake_c9].", chunks, [])

    assert valid["evidence_verified"] is True
    assert invalid["evidence_verified"] is False
    assert "fake_c9" in invalid["invalid_citations"]