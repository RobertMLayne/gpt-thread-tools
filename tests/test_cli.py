import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


class TestCLI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = Path("tmp_out")
        self.tmp_dir.mkdir(exist_ok=True)
        self.conversations = "tmp_conv.json"
        sample = [
            {
                "id": "xyz789",
                "title": "CLI Thread",
                "create_time": 1723500000.0,
                "mapping": {
                    "n1": {
                        "message": {
                            "author": {"role": "user"},
                            "create_time": 1723500001.0,
                            "content": {"parts": ["User msg"]},
                        }
                    },
                    "n2": {
                        "message": {
                            "author": {"role": "assistant"},
                            "create_time": 1723500002.0,
                            "content": {"parts": ["Assistant msg"]},
                        }
                    },
                },
            }
        ]
        with open(self.conversations, "w", encoding="utf-8") as f:
            json.dump(sample, f)

    def tearDown(self) -> None:
        if os.path.exists(self.conversations):
            os.remove(self.conversations)
        for p in self.tmp_dir.glob("*"):
            p.unlink()
        self.tmp_dir.rmdir()

    def test_list(self):
        cmd = [sys.executable, "-m", "gpt_thread_tools.cli",
               "--conversations", self.conversations,
               "--out-dir", str(self.tmp_dir),
               "--list"]
        env = dict(**os.environ, PYTHONPATH=os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        self.assertIn("CLI Thread", res.stdout)

    def test_extract(self):
        cmd = [sys.executable, "-m", "gpt_thread_tools.cli",
               "--conversations", self.conversations,
               "--out-dir", str(self.tmp_dir),
               "--select-by", "title", "--value", "CLI Thread",
               "--context-limit", "1500",
               "--reserve-instructions", "100",
               "--reserve-response", "100",
               "--overlap", "10"]
        env = dict(**os.environ, PYTHONPATH=os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
        res = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        files = list(self.tmp_dir.glob("CLI_Thread*.md"))
        self.assertTrue(files, "Expected at least one markdown export")
