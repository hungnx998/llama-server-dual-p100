#!/usr/bin/env python3
"""quick_test.py — smoke-test the running llama-server (OpenAI-compatible)."""
import json
import sys
import urllib.request

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080"

# 1. health
try:
    with urllib.request.urlopen(f"{BASE}/health", timeout=5) as r:
        print("health:", r.read().decode().strip())
except Exception as e:
    print("health FAILED:", e)
    sys.exit(1)

# 2. model list
try:
    with urllib.request.urlopen(f"{BASE}/v1/models", timeout=5) as r:
        d = json.loads(r.read())
        print("models:", [m["id"] for m in d.get("data", [])])
except Exception as e:
    print("models FAILED:", e)

# 3. chat completion
prompt = {"messages": [{"role": "user", "content": "Say exactly: P100 dual-GPU works."}]}
req = urllib.request.Request(
    f"{BASE}/v1/chat/completions",
    data=json.dumps(prompt).encode(),
    headers={"Content-Type": "application/json"},
)
try:
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read())
        print("reply:", d["choices"][0]["message"]["content"].strip())
        print("OK — server is serving chat completions.")
except Exception as e:
    print("chat FAILED:", e)
    sys.exit(1)
