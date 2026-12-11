from app.retrieval.embedder import BGEModels
from app.retrieval.vector_store import VectorStore
from app.retrieval.fts_store import FTSStore

class HybridRetriever:
    def __init__(self):
        self.models = BGEModels()
        self.vector_store = VectorStore()
        self.fts_store = FTSStore()

    def index_chunks(self, chunks: list[dict], batch_size: int = 32):
        if not chunks:
            return
        texts = [c["content"] for c in chunks]
        embeddings = self.models.embed_documents(texts, batch_size=batch_size)
        self.vector_store.upsert(chunks, embeddings)
        self.fts_store.upsert(chunks)

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid_rerank") -> list[dict]:
        candidate_k = top_k * 3
        q_emb = self.models.embed_query(query)
        vec_hits = self.vector_store.search(q_emb, top_k=candidate_k)
        bm25_hits = self.fts_store.search(query, top_k=candidate_k)

        if mode == "vector":
            return [{"chunk_id": k, **v} for k, v in list(vec_hits.items())[:top_k]]
        if mode == "bm25":
            return [{"chunk_id": k, **v} for k, v in list(bm25_hits.items())[:top_k]]

        # Reciprocal Rank Fusion (RRF)
        k_rrf = 60
        fused = {}
        for cid in set(vec_hits) | set(bm25_hits):
            score = 0.0
            if cid in vec_hits:
                score += 1.0 / (k_rrf + vec_hits[cid]["rank"])
            if cid in bm25_hits:
                score += 1.0 / (k_rrf + bm25_hits[cid]["rank"])
            meta = vec_hits.get(cid) or bm25_hits[cid]
            fused[cid] = {
                "chunk_id": cid,
                "doc_id": meta["doc_id"],
                "content": meta["content"],
                "rrf_score": round(score, 6),
            }

        candidates = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)[: top_k * 2]
        if mode == "hybrid" or not candidates:
            return candidates[:top_k]

        # Cross-Encoder Reranking
        scores = self.models.rerank(query, [c["content"] for c in candidates])
        for c, s in zip(candidates, scores):
            c["rerank_score"] = round(s, 4)

        return sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)[:top_k]