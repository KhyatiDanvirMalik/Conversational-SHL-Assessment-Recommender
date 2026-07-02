FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal on purpose (no build-essential needed since we
# avoid torch/faiss which require compiling native extensions).
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY scripts/ ./scripts/

# Catalog + index are built at image-build time so cold starts don't need
# to hit the network or recompute TF-IDF on every deploy. If app/data/catalog.json
# already exists in the build context (recommended: commit it), this just
# rebuilds the index from it; otherwise scrape_catalog.py fetches it fresh.
RUN python scripts/scrape_catalog.py || echo "WARNING: catalog scrape failed at build time, expecting a pre-built app/data/catalog.json to be present" \
    && python scripts/build_index.py

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
