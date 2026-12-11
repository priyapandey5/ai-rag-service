import os
import re
import sqlite3
from app.config import settings

class FTSStore:
    def __init__(self, db_path: str = settings.FTS_DB_PATH):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
            USING fts5(chunk_id UNINDEXED, doc_id UNINDEXED, content);
        """)
        self.conn.commit()

    def upsert(self, chunks: list[dict]):
        ids = [(c["chunk_id"],) for c in chunks]
        self.conn.executemany("DELETE FROM chunks_fts WHERE chunk_id = ?", ids)
        self.conn.executemany(
            "INSERT INTO chunks_fts (chunk_id, doc_id, content) VALUES (?, ?, ?)",
            [(c["chunk_id"], c["doc_id"], c["content"]) for c in chunks],
        )
        self.conn.commit()

    def search(self, query: str, top_k: int = 15) -> dict[str, dict]:
        tokens = re.findall(r"[A-Za-z0-9_]+", query)
        if not tokens:
            return {}
        fts_query = " OR ".join(tokens)
        rows = self.conn.execute(
            """
            SELECT chunk_id, doc_id, content
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            ORDER BY bm25(chunks_fts)
            LIMIT ?
            """,
            (fts_query, top_k),
        ).fetchall()
        return {
            cid: {"rank": rank, "content": content, "doc_id": doc_id}
            for rank, (cid, doc_id, content) in enumerate(rows, 1)
        }