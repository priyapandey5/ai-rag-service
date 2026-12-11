import json
import os
import re
import networkx as nx
from neo4j import GraphDatabase
from app.config import settings

RELATION_PATTERN = re.compile(
    r"\b([A-Z][A-Za-z0-9\-_]+(?:\s+[A-Z][A-Za-z0-9\-_]+)?)\s+"
    r"(uses|supports|integrates|improves|replaces|requires|reduces|enables|runs on|built with)\s+"
    r"([A-Za-z0-9\-_]+(?:\s+[A-Za-z0-9\-_]+)?)",
    re.IGNORECASE,
)


class SourceBackedKG:
    def __init__(self, json_path: str = settings.KG_JSON_PATH):
        self.json_path = json_path
        self.driver = None
        if settings.NEO4J_URI:
            try:
                self.driver = GraphDatabase.driver(
                    settings.NEO4J_URI,
                    auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
                )
                self.driver.verify_connectivity()
            except Exception:
                self.driver = None

        self.graph = nx.DiGraph()
        if not self.driver and os.path.exists(self.json_path):
            with open(self.json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.graph = nx.node_link_graph(data)

    def extract_and_add(self, chunk_id: str, doc_id: str, content: str) -> list[dict]:
        triples = []
        for match in RELATION_PATTERN.finditer(content):
            subj = match.group(1).strip()
            rel = match.group(2).strip().upper().replace(" ", "_")
            obj = re.sub(
                r"\s+(for|to|with|in|on|of|by)$",
                "",
                match.group(3).strip(),
                flags=re.IGNORECASE,
            )
            triple = {
                "subject": subj,
                "relation": rel,
                "object": obj,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
            }
            triples.append(triple)
            self._add_triple(triple)

        if not self.driver and triples:
            self._save_local()
        return triples

    def _add_triple(self, t: dict):
        if self.driver:
            with self.driver.session() as session:
                session.run(
                    """
                    MERGE (a:Entity {name: $subj})
                    MERGE (b:Entity {name: $obj})
                    MERGE (a)-[r:RELATES {type: $rel, chunk_id: $chunk_id, doc_id: $doc_id}]->(b)
                    """,
                    subj=t["subject"],
                    obj=t["object"],
                    rel=t["relation"],
                    chunk_id=t["chunk_id"],
                    doc_id=t["doc_id"],
                )
        else:
            self.graph.add_edge(
                t["subject"].lower(),
                t["object"].lower(),
                subject=t["subject"],
                object=t["object"],
                relation=t["relation"],
                chunk_id=t["chunk_id"],
                doc_id=t["doc_id"],
            )

    def query_context(self, query: str, limit: int = 5) -> list[dict]:
        tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9\-_]{3,}", query)}
        results = []

        if self.driver:
            with self.driver.session() as session:
                rows = session.run(
                    """
                    MATCH (a:Entity)-[r:RELATES]->(b:Entity)
                    WHERE toLower(a.name) IN $tokens OR toLower(b.name) IN $tokens
                    RETURN a.name AS subject, r.type AS relation, b.name AS object,
                           r.chunk_id AS chunk_id, r.doc_id AS doc_id
                    LIMIT $limit
                    """,
                    tokens=list(tokens),
                    limit=limit,
                )
                return [dict(r) for r in rows]

        for u, v, data in self.graph.edges(data=True):
            if u in tokens or v in tokens:
                results.append(data)
                if len(results) >= limit:
                    break
        return results

    def _save_local(self):
        os.makedirs(os.path.dirname(self.json_path), exist_ok=True)
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(nx.node_link_data(self.graph), f, indent=2)