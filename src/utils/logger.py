import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

_LOG_DIR = Path(__file__).parents[2] / "logs"
_LOG_DIR.mkdir(exist_ok=True)

SESSION_ID = str(uuid.uuid4())[:8]
_jsonl_path = _LOG_DIR / f"session_{SESSION_ID}.jsonl"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_console = logging.getLogger("studybot")


def log_event(event_type: str, data: dict) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "session_id": SESSION_ID,
        "event_type": event_type,
        "data": data,
    }
    with open(_jsonl_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    _console.info("[%s] %s", event_type, json.dumps(data)[:150])


def get_session_id() -> str:
    return SESSION_ID
