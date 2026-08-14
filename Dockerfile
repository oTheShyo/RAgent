FROM python:3.13-slim

WORKDIR /app

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Copy dependency files first for better layer caching
COPY pyproject.toml uv.lock ./

# Install system packages for PDF parsing
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN uv sync --frozen --no-dev

# Copy application code
COPY rag_module/ ./rag_module/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY data/ ./data/

# Environment defaults
ENV PYTHONUNBUFFERED=1
ENV RAG_DOCS_DIR=/app/data/docs
ENV RAG_DATA_DIR=/app/rag_data
ENV RAG_HOST=0.0.0.0
ENV RAG_PORT=8000

EXPOSE 8000

CMD ["uv", "run", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
