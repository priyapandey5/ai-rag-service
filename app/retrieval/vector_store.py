import chromadb
from app.config import settings

class VectorStore:
    def __init__(self, path: str = settings.CHROMA_PATH):
        self.client = chromadb.PersistentClient(path=path)
        self.collection = self.client.get_or_create_collection(
            name="rag_chunks",
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: list[dict], embeddings: list[list[float]]):
        self.collection.upsert(
            ids=[c["chunk_id"] for c in chunks],
            embeddings=embeddings,
            documents=[c["content"] for c in chunks],
            metadatas=[{"doc_id": c["doc_id"]} for c in chunks],
        )

    def search(self, query_embedding: list[float], top_k: int = 15) -> dict[str, dict]:
        count = self.collection.count()
        if count == 0:
            return {}
        res = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, count),
        )
        hits = {}
        for rank, (cid, doc, meta) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0]), 1
        ):
            hits[cid] = {"rank": rank, "content": doc, "doc_id": meta["doc_id"]}
        return hits