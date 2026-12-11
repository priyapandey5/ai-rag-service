import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    RERANKER_MODEL: str = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

    # Works with vLLM (http://localhost:8000/v1), Ollama, OpenAI, or Gemini OpenAI-compat endpoint
    LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # Optional Neo4j; falls back to NetworkX if empty or unreachable
    NEO4J_URI: str = os.getenv("NEO4J_URI", "")
    NEO4J_USER: str = os.getenv("NEO4J_USER", "neo4j")
    NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")

    CHROMA_PATH: str = os.getenv("CHROMA_PATH", "data/chroma")
    FTS_DB_PATH: str = os.getenv("FTS_DB_PATH", "data/fts.db")
    KG_JSON_PATH: str = os.getenv("KG_JSON_PATH", "data/kg.json")

settings = Settings()