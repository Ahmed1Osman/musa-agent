from mem0 import Memory
from dotenv import load_dotenv
import os

load_dotenv()

# fastembed uses ONNX runtime — no PyTorch/sentence-transformers needed
config = {
    "llm": {
        "provider": "groq",
        "config": {
            "model": "llama-3.3-70b-versatile",
            "api_key": os.getenv("GROQ_API_KEY"),
        },
    },
    "embedder": {
        "provider": "fastembed",
        "config": {
            "model": "BAAI/bge-small-en-v1.5",
        },
    },
    # Must match fastembed BAAI/bge-small-en-v1.5 output (384-dim).
    # mem0 defaults to 1536 (OpenAI) and silently mismatches otherwise.
    "vector_store": {
        "provider": "qdrant",
        "config": {
            "collection_name": "musa_mem0",
            "embedding_model_dims": 384,
            "path": "/tmp/musa_qdrant",
            "on_disk": True,
        },
    },
}

memory = Memory.from_config(config)


def save_memory(messages: list, user_id: str) -> None:
    """
    Save conversation turns to long-term memory.
    messages format: [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]
    """
    try:
        memory.add(messages, user_id=user_id)
        print(f"[Memory saved for user: {user_id}]")
    except Exception as e:
        print(f"[Memory save failed: {e}]")


def retrieve_memories(query: str, user_id: str, limit: int = 5) -> str:
    """
    Search memory for context relevant to the current query.
    Returns a formatted string to inject into the system prompt.
    Returns empty string if nothing found.
    """
    try:
        results = memory.search(query=query, filters={"user_id": user_id}, top_k=limit)
        if not results or not results.get("results"):
            return ""
        memories = [r["memory"] for r in results["results"]]
        formatted = "\n".join([f"- {m}" for m in memories])
        print(f"[Memory retrieved: {len(memories)} items]")
        return f"Relevant context from previous conversations:\n{formatted}"
    except Exception as e:
        print(f"[Memory retrieval failed: {e}]")
        return ""


def get_all_memories(user_id: str) -> list:
    """Return all stored memories for a user — for debugging."""
    try:
        result = memory.get_all(filters={"user_id": user_id})
        return result.get("results", [])
    except Exception as e:
        print(f"[Could not fetch memories: {e}]")
        return []
