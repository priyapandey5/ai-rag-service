import re
from app.graph.kg_store import RELATION_PATTERN


def summarize_text(text: str, max_sentences: int = 3) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?।])\s+", text.strip()) if s.strip()]
    if len(sentences) <= max_sentences:
        return " ".join(sentences)
    # Score sentences by word frequency (works for English & Hindi Unicode words)
    words = re.findall(r"[\w\u0900-\u097F]+", text.lower())
    freq = {}
    for w in words:
        if len(w) > 2:
            freq[w] = freq.get(w, 0) + 1
    scored = []
    for idx, sent in enumerate(sentences):
        s_words = re.findall(r"[\w\u0900-\u097F]+", sent.lower())
        score = sum(freq.get(w, 0) for w in s_words) / (len(s_words) + 1)
        scored.append((score, idx, sent))
    top = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return " ".join(s for _, _, s in top)


def extract_ner(text: str) -> list[dict]:
    """Lightweight NER for Organisations, Dates, Emails, Numbers, and Capitalised Entities."""
    entities = []
    patterns = [
        ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
        ("DATE", r"\b(?:\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}|\d{4}-\d{2}-\d{2})\b"),
        ("ENTITY", r"\b[A-Z][a-zA-Z0-9\-]+(?:\s+[A-Z][a-zA-Z0-9\-]+)*\b"),
    ]
    seen = set()
    for label, pat in patterns:
        for m in re.finditer(pat, text):
            val = m.group(0).strip()
            if len(val) > 1 and (val, label) not in seen:
                seen.add((val, label))
                entities.append({"text": val, "label": label})
    return entities


def extract_facts(text: str) -> list[dict]:
    facts = []
    for m in RELATION_PATTERN.finditer(text):
        obj = re.sub(r"\s+(for|to|with|in|on|of|by)$", "", m.group(3).strip(), flags=re.IGNORECASE)
        facts.append({
            "subject": m.group(1).strip(),
            "relation": m.group(2).strip().upper().replace(" ", "_"),
            "object": obj,
        })
    return facts


def summarize_meeting(transcript: str) -> dict:
    lines = [l.strip() for l in transcript.splitlines() if l.strip()]
    action_items = [
        l for l in lines
        if re.search(r"\b(will|action|todo|deadline|assign|deliver|complete|next step)\b", l, re.IGNORECASE)
    ]
    decisions = [
        l for l in lines
        if re.search(r"\b(decided|agreed|approved|finalized|confirmed)\b", l, re.IGNORECASE)
    ]
    return {
        "summary": summarize_text(transcript, max_sentences=3),
        "decisions": decisions,
        "action_items": action_items,
    }


def draft_response(topic: str, context_chunks: list[dict]) -> str:
    if not context_chunks:
        return f"Draft on '{topic}': No supporting evidence found in the knowledge base."
    bullets = "\n".join(
        f"- {c['content']} [{c['chunk_id']}]" for c in context_chunks[:3]
    )
    return f"Draft Summary: {topic}\n\nKey Grounded Points:\n{bullets}"