"""Utility helpers for token counting and text operations."""
from __future__ import annotations
import re
from typing import Optional

try:
    # Prefer tiktoken if available for accurate OpenAI-compatible tokenization.
    import tiktoken  # type: ignore
except Exception:  # pragma: no cover
    tiktoken = None  # type: ignore


class TokenCounter:
    """Token counting with optional tiktoken support and a robust fallback."""

    def __init__(self, encoding_name: Optional[str] = None) -> None:
        self._encoding = None
        if tiktoken:
            # Try modern encodings first; gracefully fallback.
            for name in (encoding_name, "o200k_base", "cl100k_base", "r50k_base"):
                if not name:
                    continue
                try:
                    self._encoding = tiktoken.get_encoding(name)
                    break
                except Exception:
                    continue

    def count(self, text: str) -> int:
        """Return token count for text."""
        if self._encoding:
            try:
                return len(self._encoding.encode(text))
            except Exception:  # pragma: no cover
                pass

        # Fallback heuristic:
        # - Split on word-ish units, punctuation, and code fences.
        # - Empirically ~4 chars/token on English; we calibrate by unit count.
        units = re.findall(r"[\w\-]+|```|\S", text, flags=re.UNICODE)
        return max(len(units), max(1, len(text) // 4))


def best_token_budget(
    context_limit: int,
    reserve_instructions: int,
    reserve_response: int,
    safety_factor: float = 0.92,
) -> int:
    """Compute max tokens available for the thread chunk payload.

    The budget accounts for prompt instructions and anticipated model output,
    then applies a safety factor to reduce edge overruns from unknown serialization.

    Returns the integer number of tokens available for the chunk content.
    """
    available = max(0, context_limit - reserve_instructions - reserve_response)
    return int(available * safety_factor)
