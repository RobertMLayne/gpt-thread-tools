import unittest
from datetime import datetime, timezone, timedelta
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from gpt_thread_tools.conversations import Message
from gpt_thread_tools.chunking import chunk_thread_markdown


def _mk_message(role: str, text: str, ts: int) -> Message:
    return Message(role=role, content=text, time=datetime.fromtimestamp(ts, tz=timezone.utc))


class TestChunking(unittest.TestCase):
    def test_basic_chunking(self):
        msgs = [
            _mk_message("user", "Hello", 1723500001),
            _mk_message("assistant", "World", 1723500002),
        ]
        md = "# Title\n\n## Transcript\n"
        chunks = chunk_thread_markdown(
            md_text=md,
            messages=msgs,
            context_limit=1000,
            reserve_instructions=100,
            reserve_response=100,
            overlap_tokens=10,
        )
        self.assertGreaterEqual(len(chunks), 1)
        for ch in chunks:
            self.assertTrue(ch.text.strip())
            self.assertGreater(ch.token_count, 0)

    def test_oversize_message_split(self):
        big_text = "A " * 10000  # large message
        msgs = [_mk_message("user", big_text, 1723500001)]
        md = "# Title\n\n## Transcript\n"
        chunks = chunk_thread_markdown(
            md_text=md,
            messages=msgs,
            context_limit=300,
            reserve_instructions=100,
            reserve_response=100,
            overlap_tokens=0,
        )
        self.assertGreater(len(chunks), 1)
        total_len = sum(len(c.text) for c in chunks)
        self.assertGreaterEqual(total_len, len(big_text) - 10)
