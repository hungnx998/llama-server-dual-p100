#!/usr/bin/env bash
# download-model.sh — fetch the Qwen 3.8 27B Q4 GGUF from Hugging Face.
#
# Q4_K_M is the recommended quant for 27B on dual 16GB P100s:
# best quality-per-GB, fits comfortably across the two cards.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models

REPO="Qwen/Qwen3.8-27B-GGUF"   # adjust if the exact repo tag differs
FILE="qwen3.8-27b-q4_k_m.gguf"
URL="https://huggingface.co/${REPO}/resolve/main/${FILE}"

echo "Downloading $URL  ->  models/$FILE"
if command -v hf >/dev/null 2>&1; then
  hf download "${REPO}" "${FILE}" --local-dir models
else
  # curl fallback (needs the 'hf' CLI for gated repos, otherwise anonymous)
  curl -L --progress-bar -o "models/$FILE" "$URL"
fi

# Compose expects this exact filename.
if [ -f "models/$FILE" ] && [ ! -f models/qwen3.8-27b-q4.gguf ]; then
  ln -sf "$FILE" models/qwen3.8-27b-q4.gguf
  echo "Linked models/$FILE -> models/qwen3.8-27b-q4.gguf"
fi
echo "Done."
