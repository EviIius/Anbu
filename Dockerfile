# Stage 1: Build lean React + Plotly telemetry UI
FROM node:22-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm ci || npm install
COPY frontend/ ./
RUN npm run build

# Stage 2: Production Python 3.12 runtime serving FastAPI + compiled UI
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GRIDPULSE_DATA_MODE=sample \
    PORT=8000

WORKDIR /app

# LightGBM requires libgomp1 on slim Debian images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY config/ ./config/
COPY src/ ./src/
COPY data/sample/ ./data/sample/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

# Pre-train zero-key demo artifacts inside image so container starts ready in seconds
RUN gridpulse train --regions DUK,ERCO --mode sample --no-figures \
    && gridpulse monitor --regions DUK,ERCO --mode sample

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:${PORT}/api/v1/health || exit 1

CMD ["sh", "-c", "uvicorn gridpulse.api.main:app --host 0.0.0.0 --port ${PORT}"]
