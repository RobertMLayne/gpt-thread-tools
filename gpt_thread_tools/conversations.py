"""Parse ChatGPT conversations.json and select a thread."""
from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class Message:
    role: str
    content: str
    time: Optional[datetime]


@dataclass
class Thread:
    id: str
    title: str
    create_time: Optional[datetime]
    messages: List[Message]


def _to_dt(ts: Optional[float]) -> Optional[datetime]:
    if ts is None:
        return None
    try:
        return datetime.fromtimestamp(ts, tz=timezone.utc)
    except Exception:
        return None


def load_threads(conversations_json_path: str) -> List[Thread]:
    """Load threads from an exported conversations.json file.

    The export format has varied slightly over time; we support common fields:
    - top-level: "conversations" or a list of objects with "id"/"title"/"create_time"/"mapping".
    - messages under "mapping": each has "message" with "author.role" and "content.parts".
    """
    with open(conversations_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    items: Iterable[Dict[str, Any]]
    if isinstance(data, dict) and "conversations" in data and isinstance(data["conversations"], list):
        items = data["conversations"]
    elif isinstance(data, list):
        items = data
    else:
        raise ValueError("Unrecognized conversations.json structure")

    threads: List[Thread] = []
    for obj in items:
        tid = obj.get("id") or obj.get("conversation_id") or obj.get("uuid") or ""
        title = obj.get("title") or "Untitled"
        create_time = _to_dt(obj.get("create_time"))

        messages: List[Message] = []
        mapping = obj.get("mapping", {})
        for node in mapping.values():
            msg = node.get("message") if isinstance(node, dict) else None
            if not msg:
                continue
            author = (msg.get("author") or {}).get("role") or "unknown"
            parts = []
            content = msg.get("content")
            if isinstance(content, dict) and "parts" in content:
                parts = [p for p in content.get("parts", []) if isinstance(p, str)]
            elif isinstance(content, list):
                parts = [p for p in content if isinstance(p, str)]
            else:
                text = msg.get("content") or ""
                if isinstance(text, str):
                    parts = [text]

            text = "\n\n".join(parts).strip()
            t = msg.get("create_time") or msg.get("update_time")
            dt = _to_dt(t)
            messages.append(Message(role=author, content=text, time=dt or create_time))

        # Sort by time if we have it; otherwise keep insertion order.
        messages.sort(key=lambda m: (m.time or create_time or datetime.min.replace(tzinfo=timezone.utc)))
        threads.append(Thread(id=str(tid), title=str(title), create_time=create_time, messages=messages))

    return threads


def select_thread(threads: List[Thread], select_by: str, value: str) -> Thread:
    key = select_by.lower()
    if key == "id":
        for t in threads:
            if t.id == value:
                return t
        raise ValueError(f"No thread with id={value}")
    if key == "title":
        for t in threads:
            if t.title == value:
                return t
        # Allow case-insensitive exact match
        for t in threads:
            if t.title.lower() == value.lower():
                return t
        raise ValueError(f"No thread with title='{value}'")
    raise ValueError("select_by must be 'id' or 'title'")
