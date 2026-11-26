# Production Dockerfile for Hugging Face Spaces (port 7860), Render, and Docker Hosts
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Install system utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy source code, animated SPA frontend, Streamlit UI, and benchmark reports
COPY src/ ./src/
COPY frontend/ ./frontend/
COPY app/ ./app/
COPY reports/ ./reports/

# Create artifact directories and build Goodbooks-10k data, SQLite DB & trained models
RUN mkdir -p data/raw data/processed models && \
    python src/bootstrap.py

EXPOSE 7860

# Start FastAPI backend + BookMind Neural Studio SPA
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-7860}"]
