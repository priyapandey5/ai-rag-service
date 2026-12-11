import re

CITATION_RE = re.compile(r"\[([A-Za-z0-9_\-]+)\]")

def verify_evidence(
    answer: str, retrieved_chunks: list[dict], kg_facts: list[dict]
) -> dict:
    valid_ids = {c["chunk_id"] for c in retrieved_chunks} | {
        f["chunk_id"] for f in kg_facts
    }
    cited_ids = CITATION_RE.findall(answer)
    invalid_citations = [cid for cid in cited_ids if cid not in valid_ids]

    return {
        "has_citations": len(cited_ids) > 0,
        "cited_chunk_ids": list(dict.fromkeys(cited_ids)),
        "invalid_citations": invalid_citations,
        "evidence_verified": len(cited_ids) > 0 and len(invalid_citations) == 0,
    }

def estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    input_per_1m: float = 0.15,
    output_per_1m: float = 0.60,
) -> float:
    """Illustrative cost estimate (defaults modeled on small hosted models; 0.0 for local vLLM)."""
    cost = (prompt_tokens / 1_000_000) * input_per_1m + (
        completion_tokens / 1_000_000
    ) * output_per_1m
    return round(cost, 6)