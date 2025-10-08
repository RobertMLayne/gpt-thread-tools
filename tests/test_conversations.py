import json
import os
import unittest
from datetime import datetime, timezone
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from gpt_thread_tools.conversations import load_threads, select_thread


class TestConversations(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = "tmp_conversations.json"
        sample = [
            {
                "id": "abc123",
                "title": "My Test Thread",
                "create_time": 1723500000.0,
                "mapping": {
                    "n1": {
                        "message": {
                            "author": {"role": "user"},
                            "create_time": 1723500001.0,
                            "content": {"parts": ["Hello"]},
                        }
                    },
                    "n2": {
                        "message": {
                            "author": {"role": "assistant"},
                            "create_time": 1723500002.0,
                            "content": {"parts": ["Hi there"]},
                        }
                    },
                },
            }
        ]
        with open(self.tmp, "w", encoding="utf-8") as f:
            json.dump(sample, f)

    def tearDown(self) -> None:
        if os.path.exists(self.tmp):
            os.remove(self.tmp)

    def test_load_threads(self):
        threads = load_threads(self.tmp)
        self.assertEqual(len(threads), 1)
        t = threads[0]
        self.assertEqual(t.id, "abc123")
        self.assertEqual(t.title, "My Test Thread")
        self.assertEqual(len(t.messages), 2)

    def test_select_by_title(self):
        threads = load_threads(self.tmp)
        t = select_thread(threads, "title", "My Test Thread")
        self.assertEqual(t.id, "abc123")

    def test_select_by_id(self):
        threads = load_threads(self.tmp)
        t = select_thread(threads, "id", "abc123")
        self.assertEqual(t.title, "My Test Thread")

    def test_select_missing(self):
        threads = load_threads(self.tmp)
        with self.assertRaises(ValueError):
            select_thread(threads, "title", "Nope")
