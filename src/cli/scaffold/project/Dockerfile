# The gateway: a small FastAPI app over the engine's HTTP API. No RAG dependencies here.
FROM python:3.11-slim

WORKDIR /app

# Non-root app user. The ingest spool directory is created owned by it with mode 0700, so the
# gateway's ownership checks pass without extra setup (see README, "Ingest jobs").
RUN groupadd --system app \
    && useradd --system --gid app --uid 10001 --home-dir /app --no-create-home app \
    && mkdir -p /var/lib/rag-service/spool \
    && chown app:app /var/lib/rag-service/spool \
    && chmod 0700 /var/lib/rag-service/spool

COPY pyproject.toml README.md ./
COPY rag_service ./rag_service
RUN pip install --no-cache-dir .
COPY config ./config

USER app
EXPOSE 8080

# One worker: ingest jobs and the audit writer live in this one process (README, "Scaling").
CMD ["uvicorn", "rag_service.main:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
