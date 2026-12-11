from openai import OpenAI
from app.config import settings

SYSTEM_PROMPT = (
    "You are a precise technical assistant. Answer the user's question using ONLY "
    "the provided context chunks and knowledge graph facts. "
    "Cite every claim inline using the exact chunk ID in square brackets, e.g. [doc1_c0]. "
    "If the context does not contain the answer, say so clearly."
)

class LLMClient:
    def __init__(self):
        self.enabled = bool(settings.LLM_API_KEY)
        self.client = (
            OpenAI(base_url=settings.LLM_BASE_URL, api_key=settings.LLM_API_KEY)
            if self.enabled
            else None
        )

    def generate(
        self, query: str, chunks: list[dict], kg_facts: list[dict]
    ) -> dict:
        context_lines = [
            f"[{c['chunk_id']}] (doc: {c['doc_id']}): {c['content']}"
            for c in chunks
        ]
        if kg_facts:
            graph_lines = [
                f"- {f['subject']} {f['relation']} {f['object']} [{f['chunk_id']}]"
                for f in kg_facts
            ]
            context_lines.append("Knowledge Graph Facts:\n" + "\n".join(graph_lines))

        context_block = "\n\n".join(context_lines)

        if not self.enabled:
            # Offline fallback so /query works even without an API key or vLLM server
            if not chunks:
                return {
                    "answer": "No relevant context found.",
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "mode": "extractive_fallback",
                }
            top = chunks[0]
            return {
                "answer": f"Based on retrieved evidence: {top['content']} [{top['chunk_id']}]",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "mode": "extractive_fallback",
            }

        resp = self.client.chat.completions.create(
            model=settings.LLM_MODEL,
            temperature=0.1,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Context:\n{context_block}\n\nQuestion: {query}",
                },
            ],
        )
        usage = resp.usage
        return {
            "answer": resp.choices[0].message.content or "",
            "prompt_tokens": usage.prompt_tokens if usage else 0,
            "completion_tokens": usage.completion_tokens if usage else 0,
            "mode": "llm",
        }