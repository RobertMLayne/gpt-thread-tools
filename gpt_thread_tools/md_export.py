"""Markdown export utilities."""
from __future__ import annotations
from datetime import timezone
from typing import List
from .conversations import Message, Thread


def thread_to_markdown(thread: Thread, include_meta: bool = True) -> str:
    lines: List[str] = []
    if include_meta:
        created = thread.create_time.astimezone(timezone.utc).isoformat() if thread.create_time else "unknown"
        lines.append(f"# {thread.title}")
        lines.append("")
        lines.append("## Metadata")
        lines.append(f"- id: `{thread.id}`")
        lines.append(f"- created_utc: {created}")
        lines.append("")
        lines.append("## Transcript")
        lines.append("")
    for msg in thread.messages:
        ts = msg.time.astimezone(timezone.utc).isoformat() if msg.time else "unknown"
        role = msg.role.capitalize()
        lines.append(f"### [{ts}] {role}")
        lines.append("")
        lines.append(msg.content if msg.content else "(no content)")
        lines.append("")
        lines.append("---")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
