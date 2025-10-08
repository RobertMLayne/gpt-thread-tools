"""Chunking logic optimized for long-context models."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List
from .util import TokenCounter, best_token_budget
from .conversations import Message


@dataclass
class Chunk:
    index: int
    start_msg: int
    end_msg: int  # inclusive
    text: str
    token_count: int


def _split_oversize_message(msg: Message, counter: TokenCounter, max_tokens: int) -> List[str]:
    """Split a single oversized message into smaller parts, preferring paragraph/line boundaries."""
    text = msg.content or ""
    parts: List[str] = []
    buf: List[str] = []
    acc = 0
    paragraphs = [p for p in text.split("\n\n") if p is not None]
    for para in paragraphs:
        t = counter.count(para + "\n\n")
        if acc + t <= max_tokens:
            buf.append(para)
            acc += t
        else:
            if buf:
                parts.append("\n\n".join(buf).strip())
                buf = []
                acc = 0
            # Split by lines if paragraph is still too large
            lines = para.splitlines()
            block: List[str] = []
            block_tokens = 0
            for line in lines:
                lt = counter.count(line + "\n")
                if block and block_tokens + lt > max_tokens:
                    parts.append("\n".join(block).strip())
                    block = [line]
                    block_tokens = lt
                else:
                    block.append(line)
                    block_tokens += lt
            if block:
                # If the block still exceeds max_tokens, split by words
                block_text = "\n".join(block).strip()
                if counter.count(block_text) > max_tokens and max_tokens > 0:
                    words = block_text.split()
                    cur: list[str] = []
                    cur_tokens = 0
                    for w in words:
                        wt = counter.count((w + " "))
                        if cur and cur_tokens + wt > max_tokens:
                            parts.append(" ".join(cur).strip())
                            cur = [w]
                            cur_tokens = wt
                        else:
                            cur.append(w)
                            cur_tokens += wt
                    if cur:
                        parts.append(" ".join(cur).strip())
                else:
                    parts.append(block_text)
    if buf:
        parts.append("\n\n".join(buf).strip())
    return [p for p in parts if p.strip()] or [text[: max_tokens * 4]]  # last resort


def _tail_tokens(text: str, counter: TokenCounter, max_tokens: int) -> str:
    """Return a suffix of `text` that is approximately `max_tokens` tokens."""
    lo, hi = 0, len(text)
    target = max_tokens
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = text[-mid:] if mid > 0 else ""
        t = counter.count(candidate)
        if t <= target:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def chunk_thread_markdown(
    md_text: str,
    messages: List[Message],
    context_limit: int = 196_000,
    reserve_instructions: int = 3_000,
    reserve_response: int = 16_000,
    safety_factor: float = 0.92,
    overlap_tokens: int = 1_000,
    encoding_name: str | None = None,
) -> List[Chunk]:
    """Token-aware chunking of a Markdown transcript.

    Strategy:
    - Compute a target budget using context limit minus reserves.
    - Fill chunks by whole messages until the budget is met.
    - If a single message exceeds the budget, split it by paragraph/line.
    - Provide token overlap between adjacent chunks for continuity.
    """
    counter = TokenCounter(encoding_name)
    target = best_token_budget(context_limit, reserve_instructions, reserve_response, safety_factor)

    chunks: List[Chunk] = []
    idx = 0
    start = 0
    n = len(messages)

    def render_msg(m: Message) -> str:
        ts = m.time.isoformat() if m.time else "unknown"
        role = m.role.capitalize()
        return f"### [{ts}] {role}\n\n{m.content or ''}\n\n---\n\n"

    while start < n:
        buf_lines: List[str] = []
        token_total = 0
        end = start - 1

        for i in range(start, n):
            candidate = render_msg(messages[i])
            c_tokens = counter.count(candidate)
            if token_total + c_tokens <= target:
                buf_lines.append(candidate)
                token_total += c_tokens
                end = i
            else:
                if token_total == 0:
                    # First message is oversize: split into multiple chunks
                    overs = _split_oversize_message(messages[i], counter, target)
                    for part in overs:
                        render = render_msg(Message(messages[i].role, part, messages[i].time))
                        tcount = counter.count(render)
                        chunks.append(Chunk(index=idx, start_msg=i, end_msg=i, text=render, token_count=tcount))
                        idx += 1
                    end = i  # consumed i via splits
                    start = i + 1
                break

        if end < start:
            # This can happen if we just split the oversize first message and moved start
            continue

        # Add token overlap
        if overlap_tokens > 0 and chunks and buf_lines:
            prev_tail = _tail_tokens(chunks[-1].text, counter, overlap_tokens)
            buf_lines = [prev_tail] + buf_lines
            token_total = counter.count("".join(buf_lines))

        if buf_lines:
            chunk_text = "".join(buf_lines)
            chunks.append(Chunk(index=idx, start_msg=start, end_msg=end, text=chunk_text, token_count=token_total))
            idx += 1
            start = end + 1

    return chunks
