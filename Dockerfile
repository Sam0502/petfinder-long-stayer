# syntax=docker/dockerfile:1
# Single-container demo: FastAPI + seeded SQLite + the serving bundle (XGBoost + ONNX photo encoder).
# Works locally (`docker run -p 7860:7860`) and on Hugging Face Spaces (Docker SDK, port 7860).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860 \
    TRUST_PROXY=1 \
    DATA_DIR=/app/runtime

# XGBoost's native OpenMP runtime needs libgomp, which slim images omit.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Only what the demo needs at runtime: backend + SPA + serving bundle (~22 MB).
COPY app ./app
COPY model_bundle ./model_bundle

# Run unprivileged. The SQLite database is created and seeded under /app/runtime on first boot.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/runtime \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/api/health', timeout=4)"

CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
