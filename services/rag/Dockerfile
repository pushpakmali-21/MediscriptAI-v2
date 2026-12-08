# ==========================================
# MediScript-AI — RAG / Medical Knowledge Service
# Port: 8003
# ==========================================
FROM python:3.11-slim AS base

RUN apt-get update && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY services/rag/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY schemas/ ./schemas/
COPY services/__init__.py ./services/__init__.py
COPY services/common ./services/common/
COPY services/rag/app ./app/

ENV PYTHONPATH=/app
ENV PORT=8003
ENV EMBEDDING_PROVIDER=ollama
ENV OLLAMA_EMBED_MODEL=nomic-embed-text
ENV RAG_STORE_PATH=/app/data/vector_store

EXPOSE 8003

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003", "--workers", "1"]
