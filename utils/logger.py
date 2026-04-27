import json
import os
from datetime import datetime
from pathlib import Path

LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "conversations.jsonl"


def setup_logger():
    """Create logs directory if it doesn't exist."""
    LOG_DIR.mkdir(exist_ok=True)


def log_turn(
    user_id: str,
    user_input: str,
    response: str,
    elapsed: float,
    was_safe: bool,
    provider: str = "unknown",
    confidence: float = 0.0,
) -> None:
    """Append one conversation turn to the JSONL log file."""
    setup_logger()
    entry = {
        "timestamp": datetime.now().isoformat(),
        "user_id": user_id,
        "input": user_input,
        "response": response,
        "elapsed_seconds": round(elapsed, 2),
        "was_safe": was_safe,
        "provider": provider,
        "confidence": round(confidence, 2),
    }
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception as e:
        print(f"[Logger error: {e}]")


def read_logs(limit: int = 10) -> list:
    """Read last N log entries — for debugging."""
    setup_logger()
    if not LOG_FILE.exists():
        return []
    try:
        lines = LOG_FILE.read_text(encoding="utf-8").strip().split("\n")
        entries = [json.loads(l) for l in lines if l.strip()]
        return entries[-limit:]
    except Exception as e:
        print(f"[Log read error: {e}]")
        return []
