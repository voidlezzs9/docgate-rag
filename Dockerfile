FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    DB_PATH=data/docgate.db

WORKDIR /app

# Install runtime dependencies only (skip dev/eval packages to keep image lean)
COPY pyproject.toml ./
RUN pip install --upgrade pip && \
    pip install \
      "fastapi>=0.115" \
      "uvicorn[standard]>=0.30" \
      "pydantic>=2.10" \
      "pydantic-settings>=2.6" \
      "httpx>=0.27" \
      "sqlite-vec>=0.1.6" \
      "fastembed>=0.5" \
      "flashrank>=0.2.10" \
      "google-genai>=1.0" \
      "opentelemetry-api>=1.24" \
      "opentelemetry-sdk>=1.24" \
      "python-dotenv>=1.0"

COPY app ./app
COPY ingest ./ingest
COPY retrieval ./retrieval
COPY ui ./ui

# Pre-build the 400-page SQLite index and warm local ONNX models at image build time
# so free-tier cloud hosts (Render / HF Spaces) pass startup healthchecks in ~2s.
# Pass --build-arg PREBUILD_CORPUS=0 for fast CI syntax/build checks.
ARG PREBUILD_CORPUS=1
RUN mkdir -p /app/data && \
    if [ "$PREBUILD_CORPUS" = "1" ]; then \
      python -m ingest.fetch_docs && \
      python -m ingest.load_corpus && \
      rm -rf /app/data/raw; \
    fi

# Run as non-root user
RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import http.client, os, sys; c = http.client.HTTPConnection('127.0.0.1', int(os.environ.get('PORT', '8000')), timeout=3); c.request('GET', '/health'); sys.exit(0 if c.getresponse().status == 200 else 1)"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
