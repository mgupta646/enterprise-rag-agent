FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY rag_agent ./rag_agent
RUN pip install . && useradd --create-home --uid 10001 app && mkdir -p /state && chown app /state
COPY data ./data
USER app

ENV RAG_TENANT_DIR=/app/data/tenants/harborview RAG_STATE_DIR=/state RAG_PROVIDER=offline
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "rag_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
