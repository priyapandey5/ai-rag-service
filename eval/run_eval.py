import json
import time
from app.retrieval.hybrid import HybridRetriever
from app.main import chunk_text

def run_benchmark():
    with open("eval/dataset.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    retriever = HybridRetriever()
    chunks = []
    for doc in data["documents"]:
        chunks.extend(chunk_text(doc["doc_id"], doc["content"], chunk_size=200, overlap=20))
    retriever.index_chunks(chunks)

    modes = ["vector", "bm25", "hybrid", "hybrid_rerank"]
    print("\n| Mode | Recall@3 | MRR | Avg Latency (ms) |")
    print("| :--- | :---: | :---: | :---: |")

    for mode in modes:
        hits = 0
        mrr_total = 0.0
        latencies = []

        for item in data["queries"]:
            t0 = time.perf_counter()
            results = retriever.search(item["query"], top_k=3, mode=mode)
            latencies.append((time.perf_counter() - t0) * 1000)

            doc_ids = [r["doc_id"] for r in results]
            if item["expected_doc_id"] in doc_ids:
                hits += 1
                rank = doc_ids.index(item["expected_doc_id"]) + 1
                mrr_total += 1.0 / rank

        n = len(data["queries"])
        recall = hits / n
        mrr = mrr_total / n
        avg_ms = sum(latencies) / n
        print(f"| `{mode}` | {recall:.2f} | {mrr:.2f} | {avg_ms:.1f} |")

if __name__ == "__main__":
    run_benchmark()