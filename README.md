# gpt-thread-tools

Small, PEP 8–compliant helper utilities to:

- Parse ChatGPT `conversations.json` (from a data export).
- Extract a single thread by **title** or **id** to a clean Markdown file.
- Pre-chunk the Markdown for upload, optimizing chunk size for long-context models
  (default: **196,000 tokens** for GPT-5 Thinking; configurable).
- Token counting uses **tiktoken** if available, with robust stdlib fallback.

## Quick start

```bash
python -m gpt_thread_tools.cli \
  --conversations /path/to/conversations.json \
  --select-by title "K8s Pipeline Debug" \
  --value "K8s Pipeline Debug" \
  --out-dir ./out \
  --context-limit 196000 \
  --reserve-instructions 3000 \
  --reserve-response 16000 \
  --overlap 1000
