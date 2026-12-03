# AI Invoice Auditor - agent image
# Layers are ordered by how often they change:
#   1. OS packages (rarely)  2. Python deps (sometimes)  3. app code (constantly)
# so editing app code never reinstalls Python dependencies.

FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# ---- 1. System packages: Tesseract + language packs, Poppler for PDF rendering.
# One tesseract-ocr-<lang> pack per language in the dataset (eng spa deu by default).
ARG OCR_LANG_PACKS="eng spa deu"
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        $(for l in $OCR_LANG_PACKS; do echo "tesseract-ocr-$l"; done) \
        poppler-utils \
 && rm -rf /var/lib/apt/lists/*

# ---- Unprivileged user (UID matches a typical host user so bind-mounted folders stay writable)
ARG APP_UID=1000
RUN useradd --create-home --uid ${APP_UID} --shell /usr/sbin/nologin appuser

WORKDIR /app

# ---- 2. Python dependencies (cached unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---- 3. Application code (changes most often, so it comes last). .dockerignore keeps out .env, tests, venv
COPY . .
RUN mkdir -p /app/data/incoming /app/data/reports \
 && chown -R appuser:appuser /app/data

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

# Long-lived foreground server. One worker on purpose: the folder watcher must run exactly once.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
