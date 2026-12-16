# SentinelGraph production image (Phase 5). Build only; go-live is an
# owner decision with a named target (docs/deployment.md).
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS production
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app \
    SENTINEL_ENV=production
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home /app sentinelgraph
COPY requirements-lock.txt ./
RUN pip install --no-cache-dir torch==2.15.0 \
      --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-lock.txt
COPY src/ /app/src/
COPY models/ /app/models/
COPY reports/ /app/reports/
COPY scripts/manage_tenants.py scripts/model_registry.py \
     scripts/backup_restore.py /app/scripts/
COPY --from=frontend-builder /app/frontend/dist /app/frontend/dist
RUN mkdir -p /app/data /app/logs \
    && chown -R sentinelgraph:sentinelgraph /app/data /app/logs /app/models
USER sentinelgraph
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -f http://localhost:8080/health/live || exit 1
CMD ["python", "-m", "src.api.server", "8080"]
