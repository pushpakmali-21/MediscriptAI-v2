# ==========================================
# MediScript-AI — Entity Extraction / NER Service
# Port: 8002
# ==========================================
FROM python:3.11-slim AS base

RUN apt-get update && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY services/extraction/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY schemas/ ./schemas/
COPY services/__init__.py ./services/__init__.py
COPY services/common ./services/common/
COPY services/extraction/app ./app/

ENV PYTHONPATH=/app
ENV PORT=8002

EXPOSE 8002

HEALTHCHECK --interval=15s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8002/health')"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002", "--workers", "1"]
