from sentence_transformers import SentenceTransformer, CrossEncoder
from app.config import settings

class BGEModels:
    def __init__(self):
        self.embedder = SentenceTransformer(settings.EMBEDDING_MODEL)
        self.reranker = CrossEncoder(settings.RERANKER_MODEL)

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        return self.embedder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).tolist()

    def embed_query(self, query: str) -> list[float]:
        # BGE v1.5 retrieval instruction prefix
        prefixed = f"Represent this sentence for searching relevant passages: {query}"
        return self.embedder.encode(
            [prefixed],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

    def rerank(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [(query, p) for p in passages]
        scores = self.reranker.predict(pairs)
        return [float(s) for s in scores]