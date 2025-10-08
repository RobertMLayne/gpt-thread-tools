"""Command-line interface for gpt-thread-tools."""
from __future__ import annotations
import argparse
from pathlib import Path
from .conversations import load_threads, select_thread
from .md_export import thread_to_markdown
from .chunking import chunk_thread_markdown


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract and chunk ChatGPT conversations.json threads.")
    parser.add_argument("--conversations", required=True, help="Path to conversations.json")
    parser.add_argument("--select-by", choices=["title", "id"], default="title", help="Selection key")
    parser.add_argument("--value", help="Exact title or id to select (required unless --list)")
    parser.add_argument("--list", action="store_true", help="List available conversations and exit")
    parser.add_argument("--out-dir", required=True, help="Output directory")
    parser.add_argument("--context-limit", type=int, default=196000, help="Model context tokens")
    parser.add_argument("--reserve-instructions", type=int, default=3000, help="Reserved tokens for your prompt")
    parser.add_argument("--reserve-response", type=int, default=16000, help="Reserved tokens for model's answer")
    parser.add_argument("--overlap", type=int, default=1000, help="Token overlap between chunks")
    parser.add_argument("--encoding", default=None, help="Tokenizer encoding name (e.g., o200k_base)")
    return parser.parse_args()


def main() -> None:
    ns = parse_args()
    out_dir = Path(ns.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    threads = load_threads(ns.conversations)
    if ns.list:
        for t in threads:
            ct = t.create_time.isoformat() if t.create_time else "unknown"
            print(f"{t.id}\t{ct}\t{t.title}")
        return

    if not ns.value:
        raise SystemExit("--value is required unless --list is used")

    thread = select_thread(threads, ns.select_by, ns.value)
    md = thread_to_markdown(thread, include_meta=True)
    base_name = _safe_name(f"{thread.title}".strip() or "thread")

    # Write full export
    full_path = out_dir / f"{base_name}.md"
    full_path.write_text(md, encoding="utf-8")

    # Chunk the transcript
    chunks = chunk_thread_markdown(
        md_text=md,
        messages=thread.messages,
        context_limit=ns.context_limit,
        reserve_instructions=ns.reserve_instructions,
        reserve_response=ns.reserve_response,
        overlap_tokens=ns.overlap,
        encoding_name=ns.encoding,
    )
    for ch in chunks:
        p = out_dir / f"{base_name}.part{ch.index+1:02d}.md"
        p.write_text(ch.text, encoding="utf-8")

    print(f"Wrote {full_path}")
    print(f"Wrote {len(chunks)} chunk file(s).")


def _safe_name(name: str) -> str:
    keep = [c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip()]
    collapsed = "".join(keep).strip("_")
    return collapsed[:120] if collapsed else "thread"


if __name__ == "__main__":
    main()
