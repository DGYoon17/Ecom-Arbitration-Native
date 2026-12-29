# ==============================================================================
# Multi-Stage Dockerfile: Separate lean 'backend' image & lightweight 'console' UI image
# ==============================================================================
FROM python:3.11-slim AS base

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# --- Target 1: Lean Backend (FastAPI / MCP Servers / ARQ Worker / DB Init) ---
FROM base AS backend

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY engine ./engine
COPY domain ./domain
COPY vision ./vision
COPY memory ./memory
COPY mcp_servers ./mcp_servers
COPY workers ./workers
COPY api ./api
COPY data_seed ./data_seed
COPY eval ./eval
COPY infra ./infra

RUN pip install --upgrade pip && pip install -e . \
    && mkdir -p /app/storage/images /app/storage/tool_spill /app/eval/reports

EXPOSE 8000 8101 8102

# --- Target 2: Lightweight Streamlit Console (HTTP-only client, zero DB/MCP deps) ---
FROM base AS console

COPY pyproject.toml README.md ./
COPY web_console ./web_console

RUN pip install --upgrade pip && pip install "streamlit>=1.40.0" "plotly>=5.24.0" "pandas>=2.2.3" "httpx>=0.27.2" \
    && mkdir -p /app/storage/images /app/eval/reports

EXPOSE 8501
