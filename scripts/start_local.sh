#!/usr/bin/env bash
# Launch the 100% local offline MediScript AI stack natively on macOS.
# Prerequisites: Ollama running locally with gemma:7b, qwen3.5:4b, nomic-embed-text.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export ENV="${ENV:-development}"
export USE_LOCAL_LLM=true
export KMP_DUPLICATE_LIB_OK=TRUE
export USE_LEGACY_GEMINI=false
export USE_LOCAL_VLM_OCR=true
export EMBEDDING_PROVIDER=ollama
export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"
export OLLAMA_MODEL="${OLLAMA_MODEL:-gemma:7b}"
export OLLAMA_VLM_MODEL="${OLLAMA_VLM_MODEL:-qwen3.5:4b}"
export OLLAMA_EMBED_MODEL="${OLLAMA_EMBED_MODEL:-nomic-embed-text}"
export RAG_SERVICE_URL="http://127.0.0.1:8003"
export RAG_STORE_PATH="$ROOT_DIR/data/vector_store"
export COOKIE_SECURE="${COOKIE_SECURE:-false}"

# Generate ephemeral random service tokens if not already provided
INTERNAL_TOKEN_VAL="${INTERNAL_API_TOKEN:-$(.venv/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"
ADMIN_TOKEN_VAL="${ADMIN_API_TOKEN:-$(.venv/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"
export JWT_SECRET_KEY="${JWT_SECRET_KEY:-$(.venv/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"
export DATA_ENCRYPTION_KEY="${DATA_ENCRYPTION_KEY:-$(.venv/bin/python3 -c 'import secrets; print(secrets.token_urlsafe(32))')}"

cleanup() {
  echo ""
  echo "Stopping local MediScript AI services..."
  kill "${RAG_PID:-}" "${BACKEND_PID:-}" "${FRONTEND_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [ ! -f "$RAG_STORE_PATH/index.faiss" ]; then
  echo "Vector store missing. Indexing local corpus into $RAG_STORE_PATH..."
  .venv/bin/python3 scripts/ingest_medical_kb.py --direct
fi

echo "Starting RAG service on http://127.0.0.1:8003 ..."
INTERNAL_API_TOKEN="$INTERNAL_TOKEN_VAL" ADMIN_API_TOKEN="$ADMIN_TOKEN_VAL" \
  PYTHONPATH="$ROOT_DIR:$ROOT_DIR/services/rag" \
  .venv/bin/uvicorn services.rag.app.main:app --host 127.0.0.1 --port 8003 &
RAG_PID=$!

echo "Starting Backend API on http://127.0.0.1:8000 ..."
# Deliberately omit ADMIN_API_TOKEN from backend-api runtime environment
INTERNAL_API_TOKEN="$INTERNAL_TOKEN_VAL" \
  PYTHONPATH="$ROOT_DIR:$ROOT_DIR/services/backend-api" \
  .venv/bin/uvicorn services.backend-api.app.main:app --host 127.0.0.1 --port 8000 &
BACKEND_PID=$!

echo "Starting Next.js Frontend on http://127.0.0.1:3000 ..."
(
  cd "$ROOT_DIR/frontend"
  NEXT_PUBLIC_API_URL="http://127.0.0.1:8000/api" npm run dev
) &
FRONTEND_PID=$!

echo ""
echo "MediScript AI Offline Stack Running:"
echo "  Frontend: http://localhost:3000/scan"
echo "  Backend:  http://localhost:8000/docs"
echo "  RAG:      http://localhost:8003/health"
echo "Press Ctrl+C to stop all services."

wait
