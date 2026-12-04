#!/usr/bin/env bash
# start.sh — build & launch the dual-P100 llama-server.
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Checking prerequisites"
command -v docker >/dev/null   || { echo "docker not found"; exit 1; }
command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found (install NVIDIA driver + nvidia-container-toolkit)"; exit 1; }

nvidia-smi -L
[ -f models/qwen3.8-27b-q4.gguf ] || { echo "Missing models/qwen3.8-27b-q4.gguf — download the Qwen 3.8 27B Q4 GGUF into ./models/"; exit 1; }

echo "==> Building image (first run compiles llama.cpp with CUDA, takes a while)"
docker compose build --quiet

echo "==> Starting llama-server"
docker compose up -d

echo
echo "==> Waiting for health check on http://localhost:8080/health"
for i in $(seq 1 60); do
  if curl -sf http://localhost:8080/health >/dev/null 2>&1; then
    echo "Server is UP."
    echo
    echo "Try it (OpenAI-compatible):"
    echo "  curl http://localhost:8080/v1/chat/completions \\"
    echo "    -H 'Content-Type: application/json' \\"
    echo "    -d '{\"messages\":[{\"role\":\"user\",\"content\":\"Hello\"}]}'"
    exit 0
  fi
  sleep 2
done
echo "Timed out — check: docker compose logs -f llama"
exit 1
